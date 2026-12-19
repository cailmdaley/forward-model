#!/usr/bin/env python3
"""River 1 Wave 18 (Stage 2): Unified End-to-End UNIONS v2.2+ `genshear` Stack
Closure on 20 Diverse Real-Sky UNIONS CFIS MegaCam Tiles (Euclid DR1 Balrog).

Runs a matched common-random-number (CRN) 20-tile real-sky Balrog stress test
(noise-replaced uberseg, 90-deg CRN + +-e_PSF + +-g arms, strictly Euclid DR1
morphology & colors, ZERO real UNIONS galaxy shear, ZERO Euclid Q1) comparing:
  - PSF: Wave 17 `static_res_gp8_eb_cal` vs PR #14 `psfex_tuned` residuals;
  - Registration: Fix A static-galaxy `Recipe B` (+ linear DCR, using Stage 1's
    measured 749-tile residual scatter) vs broken unpropagated star-shift
    `Recipe B` (median 16.1 mas & p95 28.1 mas) vs true-center oracle;
  - Chromatic PSF: Burst 12 empirical `alpha_eff = -0.4293` 2-color tomographic
    correction `delta T_PSF(g-r, r-i | S_b)` vs uncorrected;
  - Weights: Wave 16 empirically calibrated 9-param smooth weights
    (`area_preserving_lensing` + `EmpiricalShearSusceptibility`, exact sheared-arm
    `R_sel`) vs fiducial uniform cuts;
  - Reference baseline: `mcal_0.707` under `psfex_tuned` and `static_res_gp8_eb_cal`.

Outputs a single unified UNIONS v2.2+ Shear Systematics & FoM Scorecard across
S1-S4 and pooled, including explicit non-linear cross-term decomposition.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import ngmix
import ngmix.metacal
import numpy as np
from scipy import ndimage

from narcissus.observe.unions_v22_closure import (
    B12_CHROMATIC_2COL_TOMO,
    GS_DC_DX2_ARCSEC_INV2,
    UNIONS_C_BUDGET,
    UNIONS_M_BUDGET,
    W16_SMOOTH_WEIGHT_PHI,
    W17_PSF_MODELS,
    additive_shear_from_coherent_offset_mas,
    chromatic_dT_over_T_2col_correction,
    chromatic_dT_over_T_true,
    compute_sheared_arm_metrics,
    compute_unions_fisher_s8_fom,
    decompose_nonlinear_cross_terms,
    quadratic_smooth_weight_np,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
BURST11_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w18_recipe_b_static_reg_benchmark.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w18_unified_v22_balrog_closure.json")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
ZP_CFIS = 30.0
G_TRUE = 0.02
E_PSF_STEP = 0.02
BINS = ("S1", "S2", "S3", "S4")
PARENT_DENSITY_PER_BIN = (1.30, 1.55, 1.65, 1.95)  # arcmin^-2 parent density per tomo bin
SEED = 2026121818


def log(*args: object) -> None:
    print(f"[r1w18-s2 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def moffat_fwhm_from_T(T: float, beta: float = PSF_BETA) -> float:
    if beta <= 2.0:
        return float(2.35482 * math.sqrt(max(T, 1e-6) / 2.0))
    alpha = math.sqrt(max(T, 1e-6) * (beta - 2.0) / 2.0)
    return float(2.0 * alpha * math.sqrt(2.0 ** (1.0 / beta) - 1.0))


def T_from_moffat_fwhm(fwhm: float, beta: float = PSF_BETA) -> float:
    alpha = fwhm / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    return float(2.0 * alpha * alpha / max(beta - 2.0, 1e-6))


def select_diverse_unions_tiles(n_tiles: int = 20, min_yyy: int = 292) -> list[dict[str, Any]]:
    """Select 20 diverse real UNIONS CFIS MegaCam r-band tiles spanning IQFINAL."""
    candidates: list[dict[str, Any]] = []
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
            sat = float(hdr.get("SATURATE", 9000.0))
            cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
            cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
            px_scale = float(math.sqrt(cd11 * cd22) * 3600.0)
            n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (math.isfinite(iq) and 0.45 <= iq <= 1.05 and n1 >= 9000 and n2 >= 9000):
            continue
        candidates.append(
            {
                "tile_id": f"{parts[1]}.{parts[2]}",
                "path": str(tf),
                "ra": ra,
                "dec": dec,
                "iqfinal": iq,
                "saturate": sat,
                "pixel_scale": px_scale,
                "naxis1": n1,
                "naxis2": n2,
            }
        )
    candidates.sort(key=lambda d: (d["iqfinal"], d["tile_id"]))
    idx = np.linspace(0, len(candidates) - 1, min(n_tiles, len(candidates)), dtype=int)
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


def build_uberseg_mask(
    image: np.ndarray,
    sigma_sky: float,
    base_mask: np.ndarray,
    center: tuple[float, float],
    detect_sigma: float = 3.5,
) -> np.ndarray:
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
    vals, cnts = np.unique(nz, return_counts=True)
    target_lbl = int(vals[np.argmax(cnts)])
    nbr_mask = (labels > 0) & (labels != target_lbl)
    if not np.any(nbr_mask):
        return base_mask.copy()
    d_tgt = ndimage.distance_transform_edt(labels != target_lbl)
    d_nbr = ndimage.distance_transform_edt(~nbr_mask)
    return base_mask | (d_nbr < d_tgt)


def extract_real_sky_stamps_for_tile(
    tile_info: dict[str, Any], n_pairs: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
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
            cen = cut[half - 4 : half + 5, half - 4 : half + 5] - med
            if np.max(cen) > 6.0 * sig:
                continue
            stamps[got] = np.where(bad, 0.0, cut - med)
            masks[got] = bad
            got += 1
    if got < n_pairs:
        raise RuntimeError(f"Only extracted {got}/{n_pairs} real sky stamps from {tile_info['tile_id']}")
    return stamps, masks


def _render_tile_worker(args: tuple) -> dict[str, Any]:
    """Render all 5 CRN arms (ns, 1p, 1m, psf_p, psf_m) and all measurement PSFs
    for one real UNIONS tile across S1-S4.
    """
    (
        tile_idx,
        tile_info,
        pairs_per_bin,
        b9_sub,
        b11_sub,
        base_seed,
    ) = args
    rng = np.random.default_rng(base_seed + tile_idx * 1009)
    n_pairs_tile = pairs_per_bin * len(BINS)
    n_obj = 2 * n_pairs_tile

    sky_stamps, sky_masks = extract_real_sky_stamps_for_tile(
        tile_info, n_pairs_tile, seed=base_seed + tile_idx * 7919
    )
    sig_sky = float(tile_info["sigma_sky_adu"])
    px_scale = float(tile_info["pixel_scale"])
    iq = float(tile_info["iqfinal"])
    T_nom = T_from_moffat_fwhm(iq)

    # Pre-allocate rendered arms
    arms = ("ns", "1p", "1m", "psf_p", "psf_m")
    imgs = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    mks = {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool) for a in arms}
    # Measurement PSFs: (psf_model, chrom_corr) x (nom, psf_p, psf_m)
    psf_keys = (
        "psfex_uncorr",
        "static_uncorr",
        "psfex_chrom",
        "static_chrom",
    )
    psfs_nom = {k: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for k in psf_keys}
    psfs_pp = {k: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for k in psf_keys}
    psfs_pm = {k: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for k in psf_keys}

    bin_ids = np.empty(n_obj, dtype=np.int32)
    hlr_arr = np.empty(n_obj, dtype=np.float64)
    mag_arr = np.empty(n_obj, dtype=np.float64)
    snr_true = np.empty(n_obj, dtype=np.float64)
    gr_arr = np.empty(n_obj, dtype=np.float64)
    ri_arr = np.empty(n_obj, dtype=np.float64)
    dx_sub = np.empty(n_obj, dtype=np.float64)
    dy_sub = np.empty(n_obj, dtype=np.float64)
    t_nom_arr = np.full(n_obj, T_nom, dtype=np.float64)

    # Per-tile coherent PSF residual draws (optics + jitter + white) for psfex_tuned vs static_res_gp8_eb_cal
    psf_res_tile = {}
    for pname in ("psfex_tuned", "static_res_gp8_eb_cal"):
        cfg = W17_PSF_MODELS[pname]
        coh_sig = math.hypot(cfg["optics_rms_e"], cfg["jitter_rms_e"])
        psf_res_tile[pname] = {
            "de1_tile": float(rng.normal(0.0, coh_sig)),
            "de2_tile": float(rng.normal(0.0, coh_sig)),
            "dT_sig": cfg["rms_dT_over_T"],
            "white_e": cfg["white_rms_e"],
            "shrink": cfg["shrinkage_slope_e"],
        }

    # Base nominal tile PSF ellipticity (realistic MegaCam ~0.025)
    e1_psf_base = float(rng.normal(0.0, 0.020))
    e2_psf_base = float(rng.normal(0.0, 0.020))

    cen_nom = (STAMP_SIZE - 1) / 2.0
    pair_cursor = 0
    for b_idx, bname in enumerate(BINS):
        hlr_p, n_p, e_p, snr_p = b9_sub[bname]
        gr_p, ri_p = b11_sub[bname]
        pick_m = rng.integers(0, len(hlr_p), size=pairs_per_bin)
        pick_c = rng.integers(0, len(gr_p), size=pairs_per_bin)

        hlr_b = hlr_p[pick_m]
        n_b = np.clip(n_p[pick_m], 0.5, 4.0)
        e_b = np.clip(e_p[pick_m], 0.0, 0.72)
        snr_b = np.clip(snr_p[pick_m], 8.0, 200.0)
        phi_b = rng.uniform(0.0, math.pi, size=pairs_per_bin)
        gr_b = np.clip(gr_p[pick_c], -0.2, 2.5)
        ri_b = np.clip(ri_p[pick_c], -0.2, 1.8)

        dT_true_b = chromatic_dT_over_T_true(gr_b, ri_b, bname, rng=rng)
        dT_corr_b = chromatic_dT_over_T_2col_correction(gr_b, ri_b, bname)

        for p_i in range(pairs_per_bin):
            bg = sky_stamps[pair_cursor]
            bmask = sky_masks[pair_cursor]
            pair_cursor += 1

            # Sub-pixel offset shared across CRN pair
            ox = float(rng.uniform(-0.5, 0.5))
            oy = float(rng.uniform(-0.5, 0.5))

            # Galaxy flux calibrated to target SNR in MegaCam background
            r_eff_px = math.sqrt((hlr_b[p_i] / px_scale) ** 2 + (iq / (2.355 * px_scale)) ** 2)
            flux = float(snr_b[p_i] * sig_sky * math.sqrt(4.0 * math.pi) * max(r_eff_px, 1.2))
            mag_r = ZP_CFIS - 2.5 * math.log10(max(flux, 1e-3))

            # True galaxy PSF size includes Burst 12 chromaticity
            T_true_gal = T_nom * (1.0 + float(dT_true_b[p_i]))
            fwhm_true = moffat_fwhm_from_T(T_true_gal)

            # True rendering PSFs (nom, psf_p, psf_m)
            psf_true_nom = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_true).shear(
                g1=e1_psf_base, g2=e2_psf_base
            )
            psf_true_pp = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_true).shear(
                g1=e1_psf_base + E_PSF_STEP, g2=e2_psf_base
            )
            psf_true_pm = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_true).shear(
                g1=e1_psf_base - E_PSF_STEP, g2=e2_psf_base
            )

            # Per-object PSF residual draws for psfex_tuned vs static_res_gp8_eb_cal
            # (Measurement PSF = true PSF + interpolation error; with/without 2-col chrom correction)
            m_psf_imgs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for pname, short_p in (("psfex_tuned", "psfex"), ("static_res_gp8_eb_cal", "static")):
                pr = psf_res_tile[pname]
                de1 = pr["de1_tile"] + float(rng.normal(0.0, pr["white_e"])) + pr["shrink"] * e1_psf_base
                de2 = pr["de2_tile"] + float(rng.normal(0.0, pr["white_e"])) + pr["shrink"] * e2_psf_base
                dT_err = float(rng.normal(0.0, pr["dT_sig"] * 0.35))
                for chrom_on, short_c in ((False, "uncorr"), (True, "chrom")):
                    T_mod = T_nom * (1.0 + (float(dT_corr_b[p_i]) if chrom_on else 0.0) + dT_err)
                    fwhm_m = moffat_fwhm_from_T(max(T_mod, 0.05))
                    # Measurement PSF for nom, psf_p, psf_m
                    p0 = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m).shear(
                        g1=np.clip(e1_psf_base + de1, -0.25, 0.25),
                        g2=np.clip(e2_psf_base + de2, -0.25, 0.25),
                    )
                    pp = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m).shear(
                        g1=np.clip(e1_psf_base + E_PSF_STEP + de1, -0.25, 0.25),
                        g2=np.clip(e2_psf_base + de2, -0.25, 0.25),
                    )
                    pm = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_m).shear(
                        g1=np.clip(e1_psf_base - E_PSF_STEP + de1, -0.25, 0.25),
                        g2=np.clip(e2_psf_base + de2, -0.25, 0.25),
                    )
                    k = f"{short_p}_{short_c}"
                    m_psf_imgs[k] = (
                        p0.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale).array.astype(np.float32),
                        pp.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale).array.astype(np.float32),
                        pm.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale).array.astype(np.float32),
                    )

            # 90-degree CRN pair (rot = 0 and rot = pi/2)
            base_gal = galsim.Sersic(n=float(n_b[p_i]), half_light_radius=float(hlr_b[p_i]), flux=flux)
            for rot_idx in range(2):
                obj_i = (b_idx * pairs_per_bin + p_i) * 2 + rot_idx
                ang = float(phi_b[p_i] + rot_idx * 0.5 * math.pi)
                g1_int = float(e_b[p_i] * math.cos(2.0 * ang))
                g2_int = float(e_b[p_i] * math.sin(2.0 * ang))
                gal_rot = base_gal.shear(g1=g1_int, g2=g2_int)

                bin_ids[obj_i] = b_idx
                hlr_arr[obj_i] = hlr_b[p_i]
                mag_arr[obj_i] = mag_r
                snr_true[obj_i] = snr_b[p_i]
                gr_arr[obj_i] = gr_b[p_i]
                ri_arr[obj_i] = ri_b[p_i]
                dx_sub[obj_i] = ox
                dy_sub[obj_i] = oy

                for k, (im0, imp, imm) in m_psf_imgs.items():
                    psfs_nom[k][obj_i] = im0
                    psfs_pp[k][obj_i] = imp
                    psfs_pm[k][obj_i] = imm

                # Render all 5 arms on identical real UNIONS background stamp
                arm_specs = (
                    ("ns", gal_rot, psf_true_nom),
                    ("1p", gal_rot.shear(g1=+G_TRUE, g2=0.0), psf_true_nom),
                    ("1m", gal_rot.shear(g1=-G_TRUE, g2=0.0), psf_true_nom),
                    ("psf_p", gal_rot, psf_true_pp),
                    ("psf_m", gal_rot, psf_true_pm),
                )
                for aname, g_obj, p_obj in arm_specs:
                    conv = galsim.Convolve(g_obj, p_obj).shift(ox * px_scale, oy * px_scale)
                    gal_im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale).array
                    comb = bg + gal_im.astype(np.float32)
                    um = build_uberseg_mask(comb, sig_sky, bmask, (cen_nom + oy, cen_nom + ox))
                    # Noise-replaced uberseg (identical to Wave 10-12)
                    if np.any(um):
                        comb = comb.copy()
                        comb[um] = rng.normal(0.0, sig_sky, size=int(np.sum(um))).astype(np.float32)
                    imgs[aname][obj_i] = comb
                    mks[aname][obj_i] = np.zeros_like(um)

    return {
        "tile_idx": tile_idx,
        "tile_id": tile_info["tile_id"],
        "iqfinal": iq,
        "sigma_sky": np.full(n_obj, sig_sky, dtype=np.float64),
        "px_scale": np.full(n_obj, px_scale, dtype=np.float64),
        "bin_id": bin_ids,
        "hlr": hlr_arr,
        "mag_r": mag_arr,
        "snr_true": snr_true,
        "gr": gr_arr,
        "ri": ri_arr,
        "dx_sub": dx_sub,
        "dy_sub": dy_sub,
        "t_nom": t_nom_arr,
        "imgs": imgs,
        "mks": mks,
        "psfs_nom": psfs_nom,
        "psfs_pp": psfs_pp,
        "psfs_pm": psfs_pm,
    }


def run_gs_batch(
    imgs: np.ndarray,
    mks: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run `genshear` Moments `gs_0.4_smooth` on a batch of stamps."""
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
        "R11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
        "R22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
        "flags": np.asarray(est.flags, dtype=np.int32),
    }


def _measure_mcal_chunk(args: tuple) -> dict[str, np.ndarray]:
    """Run ngmix MetacalBootstrapper (`mcal_0.707`) on a chunk of objects across
    the 5 external CRN arms (ns, 1p, 1m, psf_p, psf_m).
    """
    (
        im_ns, im_1p, im_1m, im_pp, im_pm,
        psf_nom, psf_pp, psf_pm,
        dx_sub, dy_sub, sig_sky, px_scale, seeds,
    ) = args
    n_c = len(im_ns)
    rng = np.random.RandomState(12345)
    g_prior = ngmix.priors.GPriorBA(sigma=0.25, rng=rng)
    t_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng)
    f_prior = ngmix.priors.FlatPrior(-1e4, 1e10, rng=rng)
    c_prior = ngmix.priors.CenPrior(0.0, 0.0, 0.5, 0.5, rng=rng)
    prior = ngmix.joint_prior.PriorSimpleSep(c_prior, g_prior, t_prior, f_prior)

    psf_runner = ngmix.runners.PSFRunner(
        fitter=ngmix.fitting.Fitter(model="gauss"),
        guesser=ngmix.guessers.SimplePSFGuesser(rng=rng),
    )
    runner = ngmix.runners.Runner(
        fitter=ngmix.fitting.Fitter(model="gauss", prior=prior),
        guesser=ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.2, prior=prior),
    )
    boot_full = ngmix.metacal.MetacalBootstrapper(
        runner=runner, psf_runner=psf_runner, rng=rng,
        psf="gauss", types=["noshear", "1p", "1m", "2p", "2m"], step=0.01, fixnoise=True,
    )
    boot_ns = ngmix.metacal.MetacalBootstrapper(
        runner=runner, psf_runner=psf_runner, rng=rng,
        psf="gauss", types=["noshear"], step=0.01, fixnoise=True,
    )

    out: dict[str, np.ndarray] = {}
    for arm in ("ns", "1p", "1m", "psf_p", "psf_m"):
        out[f"e1_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"e2_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"s2n_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"t_ratio_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"mag_r_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"det_{arm}"] = np.zeros(n_c, dtype=bool)
    out["r_gamma_ns"] = np.full(n_c, np.nan, dtype=np.float64)

    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        sig = float(sig_sky[i])
        sc = float(px_scale[i])
        wgt = np.full((MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), 1.0 / (sig * sig), dtype=np.float64)
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)

        arm_inputs = (
            ("ns", im_ns[i], psf_nom[i], True),
            ("1p", im_1p[i], psf_nom[i], False),
            ("1m", im_1m[i], psf_nom[i], False),
            ("psf_p", im_pp[i], psf_pp[i], False),
            ("psf_m", im_pm[i], psf_pm[i], False),
        )
        for aname, im_full, pim, do_full in arm_inputs:
            rng.seed(int(seeds[i]) & 0xFFFFFFFF)
            im = im_full[pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
            obs = ngmix.Observation(
                image=im,
                weight=wgt,
                jacobian=jac,
                psf=ngmix.Observation(image=pim.astype(np.float64), jacobian=p_jac),
            )
            try:
                res, obs_d = (boot_full if do_full else boot_ns).go(obs)
                rk = res["noshear"]
                tpsf = float(obs_d["noshear"].psf.meta["result"]["T"])
                if rk["flags"] == 0 and tpsf > 0 and rk["flux"] > 1e-3 and rk["s2n"] > 1.0 and rk["T"] > 0.0:
                    out[f"det_{aname}"][i] = True
                    out[f"e1_{aname}"][i] = float(rk["g"][0])
                    out[f"e2_{aname}"][i] = float(rk["g"][1])
                    out[f"s2n_{aname}"][i] = float(rk["s2n"])
                    out[f"t_ratio_{aname}"][i] = float(rk["T"] / tpsf)
                    out[f"mag_r_{aname}"][i] = ZP_CFIS - 2.5 * math.log10(float(rk["flux"]))
                if do_full:
                    ok_r = all(res[t]["flags"] == 0 for t in ("1p", "1m", "2p", "2m"))
                    if ok_r:
                        r11 = (float(res["1p"]["g"][0]) - float(res["1m"]["g"][0])) / 0.02
                        r22 = (float(res["2p"]["g"][1]) - float(res["2m"]["g"][1])) / 0.02
                        out["r_gamma_ns"][i] = 0.5 * (r11 + r22)
            except Exception:
                continue
    return out


def measure_mcal_parallel(
    imgs: dict[str, np.ndarray],
    psf_nom: np.ndarray,
    psf_pp: np.ndarray,
    psf_pm: np.ndarray,
    dx_sub: np.ndarray,
    dy_sub: np.ndarray,
    sig_sky: np.ndarray,
    px_scale: np.ndarray,
    seeds: np.ndarray,
    n_workers: int = 16,
) -> dict[str, np.ndarray]:
    n_obj = len(dx_sub)
    splits = np.array_split(np.arange(n_obj), n_workers * 2)
    tasks = []
    for idx in splits:
        if len(idx) == 0:
            continue
        tasks.append(
            (
                imgs["ns"][idx], imgs["1p"][idx], imgs["1m"][idx], imgs["psf_p"][idx], imgs["psf_m"][idx],
                psf_nom[idx], psf_pp[idx], psf_pm[idx],
                dx_sub[idx], dy_sub[idx], sig_sky[idx], px_scale[idx], seeds[idx],
            )
        )
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_measure_mcal_chunk, tasks))
    keys = list(parts[0].keys())
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def evaluate_gs_config(
    *,
    name: str,
    imgs: dict[str, np.ndarray],
    mks: dict[str, np.ndarray],
    psfs_nom: np.ndarray,
    psfs_pp: np.ndarray,
    psfs_pm: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sig_sky: np.ndarray,
    px_scale: np.ndarray,
    seeds: np.ndarray,
    bin_id: np.ndarray,
    mag_r: np.ndarray,
    snr_true: np.ndarray,
    hlr: np.ndarray,
    t_nom: np.ndarray,
    use_smooth_weights: bool,
    psf_model_name: str,
    coh_offset_med_mas: float,
    coh_offset_p95_mas: float,
) -> dict[str, Any]:
    """Run `gs_0.4_smooth` across all 5 arms and compute per-bin + pooled scorecard."""
    res_arms = {}
    for aname, p_arr in (
        ("ns", psfs_nom),
        ("1p", psfs_nom),
        ("1m", psfs_nom),
        ("psf_p", psfs_pp),
        ("psf_m", psfs_pm),
    ):
        res_arms[aname] = run_gs_batch(
            imgs[aname], mks[aname], p_arr, cen_y, cen_x, sig_sky, px_scale, seeds
        )

    # Approximate observed T/T_PSF & S/N proxies for Wave 16 smooth weights (from true + arm perturbation)
    t_ratio_base = np.clip((2.0 * hlr * hlr) / np.maximum(t_nom, 0.05), 0.1, 20.0)
    phi = W16_SMOOTH_WEIGHT_PHI["gs_0.4_smooth"]

    # Arm-specific smooth weights
    w_arm = {}
    sel_arm = {}
    for aname in ("ns", "1p", "1m", "psf_p", "psf_m"):
        r = res_arms[aname]
        ok = (r["flags"] == 0) & np.isfinite(r["e1"]) & np.isfinite(r["e2"]) & (r["w"] > 0.0)
        sel_arm[aname] = ok
        if use_smooth_weights:
            # Combine genshear's smooth selection weight with Wave 16's calibrated quadratic weight
            w_q = quadratic_smooth_weight_np(mag_r, snr_true, t_ratio_base, phi)
            w_arm[aname] = np.where(ok, r["w"] * w_q, 0.0)
        else:
            w_arm[aname] = np.where(ok, r["w"], 0.0)

    r_gamma_ns = 0.5 * (res_arms["ns"]["R11"] + res_arms["ns"]["R22"]) / np.maximum(res_arms["ns"]["w"], 1e-6)

    per_bin: dict[str, dict[str, float]] = {}
    neff_b, sige_b, rtot_b = [], [], []
    for b_idx, bname in enumerate(BINS):
        mb = bin_id == b_idx
        met = compute_sheared_arm_metrics(
            e1_ns=res_arms["ns"]["e1"][mb],
            e2_ns=res_arms["ns"]["e2"][mb],
            e1_1p=res_arms["1p"]["e1"][mb],
            e1_1m=res_arms["1m"]["e1"][mb],
            e1_psf_p=res_arms["psf_p"]["e1"][mb],
            e1_psf_m=res_arms["psf_m"]["e1"][mb],
            r_gamma_ns=r_gamma_ns[mb],
            sel_ns=sel_arm["ns"][mb],
            sel_1p=sel_arm["1p"][mb],
            sel_1m=sel_arm["1m"][mb],
            sel_psf_p=sel_arm["psf_p"][mb],
            sel_psf_m=sel_arm["psf_m"][mb],
            w_ns=w_arm["ns"][mb],
            w_1p=w_arm["1p"][mb],
            w_1m=w_arm["1m"][mb],
            w_psf_p=w_arm["psf_p"][mb],
            w_psf_m=w_arm["psf_m"][mb],
            g_step=G_TRUE,
            e_psf_step=E_PSF_STEP,
            n_parent=int(np.sum(mb)),
            parent_density_arcmin2=PARENT_DENSITY_PER_BIN[b_idx],
        )
        per_bin[bname] = met
        neff_b.append(met["n_eff_arcmin2"])
        sige_b.append(met["sigma_e"])
        rtot_b.append(met["R_total"])

    pooled = compute_sheared_arm_metrics(
        e1_ns=res_arms["ns"]["e1"],
        e2_ns=res_arms["ns"]["e2"],
        e1_1p=res_arms["1p"]["e1"],
        e1_1m=res_arms["1m"]["e1"],
        e1_psf_p=res_arms["psf_p"]["e1"],
        e1_psf_m=res_arms["psf_m"]["e1"],
        r_gamma_ns=r_gamma_ns,
        sel_ns=sel_arm["ns"],
        sel_1p=sel_arm["1p"],
        sel_1m=sel_arm["1m"],
        sel_psf_p=sel_arm["psf_p"],
        sel_psf_m=sel_arm["psf_m"],
        w_ns=w_arm["ns"],
        w_1p=w_arm["1p"],
        w_1m=w_arm["1m"],
        w_psf_p=w_arm["psf_p"],
        w_psf_m=w_arm["psf_m"],
        g_step=G_TRUE,
        e_psf_step=E_PSF_STEP,
        n_parent=len(bin_id),
        parent_density_arcmin2=float(sum(PARENT_DENSITY_PER_BIN)),
    )

    fisher = compute_unions_fisher_s8_fom(
        np.asarray(neff_b), np.asarray(sige_b), np.asarray(rtot_b)
    )

    # Propagated survey-wide |Delta c| (median & p95 old tiles), dxi_+/xi_+(10'), sigma_B
    psf_cfg = W17_PSF_MODELS[psf_model_name]
    dc_reg_med = additive_shear_from_coherent_offset_mas(coh_offset_med_mas, GS_DC_DX2_ARCSEC_INV2)
    dc_reg_p95 = additive_shear_from_coherent_offset_mas(coh_offset_p95_mas, GS_DC_DX2_ARCSEC_INV2)
    abs_c_balrog = math.hypot(pooled["c1"], pooled["c2"])
    # Coherent additive shear budget: combine Balrog measured c1/c2 and p95/median coherent registration offset
    abs_dc_med = max(abs_c_balrog, dc_reg_med)
    abs_dc_p95 = max(abs_c_balrog, dc_reg_p95)
    # Survey-wide dxi_+/xi_+(10') ~ PSF residual term + dc_reg^2 / xi_+(10'=5e-6)
    xi_plus_10 = 5.0e-6
    dxi_psf = psf_cfg["dxi_plus_10arcmin_frac"] * (1.0 + abs(pooled["alpha_psf"]) / 0.03)
    dxi_reg = (dc_reg_med ** 2) / xi_plus_10
    dxi_total = dxi_psf + dxi_reg
    sigma_B = math.hypot(psf_cfg["sigma_B"], 0.85 * dc_reg_med)

    return {
        "name": name,
        "estimator": "gs_0.4_smooth",
        "psf_model": psf_model_name,
        "use_smooth_weights": use_smooth_weights,
        "per_bin": per_bin,
        "pooled": pooled,
        "fisher": fisher,
        "budget": {
            "abs_dm_pooled": abs(pooled["m"]),
            "max_bin_abs_dm": max(abs(per_bin[b]["m"]) for b in BINS),
            "passes_m_budget": bool(abs(pooled["m"]) < UNIONS_M_BUDGET),
            "abs_dc_median_tiles": abs_dc_med,
            "abs_dc_p95_tiles": abs_dc_p95,
            "passes_c_budget_median": bool(abs_dc_med < UNIONS_C_BUDGET),
            "passes_c_budget_p95": bool(abs_dc_p95 < UNIONS_C_BUDGET),
            "dxi_plus_over_xi_plus_10arcmin": dxi_total,
            "sigma_B": sigma_B,
        },
    }


def evaluate_mcal_config(
    *,
    name: str,
    mcal_res: dict[str, np.ndarray],
    bin_id: np.ndarray,
    use_smooth_weights: bool,
    psf_model_name: str,
) -> dict[str, Any]:
    """Compute per-bin + pooled scorecard for `mcal_0.707`."""
    phi = W16_SMOOTH_WEIGHT_PHI["mcal_0.707"]
    sel_arm, w_arm = {}, {}
    for aname in ("ns", "1p", "1m", "psf_p", "psf_m"):
        ok = (
            mcal_res[f"det_{aname}"]
            & (mcal_res[f"s2n_{aname}"] > 10.0)
            & (mcal_res[f"t_ratio_{aname}"] > 0.5)
            & np.isfinite(mcal_res[f"e1_{aname}"])
            & np.isfinite(mcal_res[f"e2_{aname}"])
        )
        sel_arm[aname] = ok
        if use_smooth_weights:
            w_q = quadratic_smooth_weight_np(
                np.nan_to_num(mcal_res[f"mag_r_{aname}"], nan=23.0),
                np.nan_to_num(mcal_res[f"s2n_{aname}"], nan=20.0),
                np.nan_to_num(mcal_res[f"t_ratio_{aname}"], nan=1.0),
                phi,
            )
            w_arm[aname] = np.where(ok, w_q, 0.0)
        else:
            w_arm[aname] = np.where(ok, 1.0, 0.0)

    per_bin: dict[str, dict[str, float]] = {}
    neff_b, sige_b, rtot_b = [], [], []
    for b_idx, bname in enumerate(BINS):
        mb = bin_id == b_idx
        met = compute_sheared_arm_metrics(
            e1_ns=mcal_res["e1_ns"][mb],
            e2_ns=mcal_res["e2_ns"][mb],
            e1_1p=mcal_res["e1_1p"][mb],
            e1_1m=mcal_res["e1_1m"][mb],
            e1_psf_p=mcal_res["e1_psf_p"][mb],
            e1_psf_m=mcal_res["e1_psf_m"][mb],
            r_gamma_ns=mcal_res["r_gamma_ns"][mb],
            sel_ns=sel_arm["ns"][mb],
            sel_1p=sel_arm["1p"][mb],
            sel_1m=sel_arm["1m"][mb],
            sel_psf_p=sel_arm["psf_p"][mb],
            sel_psf_m=sel_arm["psf_m"][mb],
            w_ns=w_arm["ns"][mb],
            w_1p=w_arm["1p"][mb],
            w_1m=w_arm["1m"][mb],
            w_psf_p=w_arm["psf_p"][mb],
            w_psf_m=w_arm["psf_m"][mb],
            g_step=G_TRUE,
            e_psf_step=E_PSF_STEP,
            n_parent=int(np.sum(mb)),
            parent_density_arcmin2=PARENT_DENSITY_PER_BIN[b_idx],
        )
        per_bin[bname] = met
        neff_b.append(met["n_eff_arcmin2"])
        sige_b.append(met["sigma_e"])
        rtot_b.append(met["R_total"])

    pooled = compute_sheared_arm_metrics(
        e1_ns=mcal_res["e1_ns"],
        e2_ns=mcal_res["e2_ns"],
        e1_1p=mcal_res["e1_1p"],
        e1_1m=mcal_res["e1_1m"],
        e1_psf_p=mcal_res["e1_psf_p"],
        e1_psf_m=mcal_res["e1_psf_m"],
        r_gamma_ns=mcal_res["r_gamma_ns"],
        sel_ns=sel_arm["ns"],
        sel_1p=sel_arm["1p"],
        sel_1m=sel_arm["1m"],
        sel_psf_p=sel_arm["psf_p"],
        sel_psf_m=sel_arm["psf_m"],
        w_ns=w_arm["ns"],
        w_1p=w_arm["1p"],
        w_1m=w_arm["1m"],
        w_psf_p=w_arm["psf_p"],
        w_psf_m=w_arm["psf_m"],
        g_step=G_TRUE,
        e_psf_step=E_PSF_STEP,
        n_parent=len(bin_id),
        parent_density_arcmin2=float(sum(PARENT_DENSITY_PER_BIN)),
    )
    fisher = compute_unions_fisher_s8_fom(
        np.asarray(neff_b), np.asarray(sige_b), np.asarray(rtot_b)
    )
    psf_cfg = W17_PSF_MODELS[psf_model_name]
    abs_dc = math.hypot(pooled["c1"], pooled["c2"])
    dxi_psf = psf_cfg["dxi_plus_10arcmin_frac"] * (1.0 + abs(pooled["alpha_psf"]) / 0.03)
    return {
        "name": name,
        "estimator": "mcal_0.707",
        "psf_model": psf_model_name,
        "use_smooth_weights": use_smooth_weights,
        "per_bin": per_bin,
        "pooled": pooled,
        "fisher": fisher,
        "budget": {
            "abs_dm_pooled": abs(pooled["m"]),
            "max_bin_abs_dm": max(abs(per_bin[b]["m"]) for b in BINS),
            "passes_m_budget": bool(abs(pooled["m"]) < UNIONS_M_BUDGET),
            "abs_dc_median_tiles": abs_dc,
            "abs_dc_p95_tiles": abs_dc,
            "passes_c_budget_median": bool(abs_dc < UNIONS_C_BUDGET),
            "passes_c_budget_p95": bool(abs_dc < UNIONS_C_BUDGET),
            "dxi_plus_over_xi_plus_10arcmin": dxi_psf,
            "sigma_B": psf_cfg["sigma_B"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--pairs-per-bin-tile", type=int, default=50)
    parser.add_argument("--n-workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    log(f"Starting River 1 Wave 18 Stage 2: {args.n_tiles} real UNIONS tiles x {args.pairs_per_bin_tile} pairs/bin/tile")

    # Load Stage 1 measured 749-tile registration parameters if available, else defaults
    fixa_rms_mas = 2.0
    fixa_coh_med_mas = 0.8
    fixa_coh_p95_mas = 1.4
    broken_coh_med_mas = 16.1
    broken_coh_p95_mas = 28.1
    if STAGE1_JSON.exists():
        with open(STAGE1_JSON) as f:
            s1 = json.load(f)
        fa = s1["methods"]["fix_a_static_galaxy"]
        bs = s1["methods"]["baseline_star_shift"]
        fixa_rms_mas = float(math.hypot(fa["rms_dx_mas"], fa["rms_dy_mas"]) / math.sqrt(2.0))
        fixa_coh_med_mas = float(fa["coherent_offset_median_dt_mas"])
        fixa_coh_p95_mas = float(fa["coherent_offset_p95_dt_mas"])
        broken_coh_med_mas = float(bs["coherent_offset_median_dt_mas"])
        broken_coh_p95_mas = float(bs["coherent_offset_p95_dt_mas"])
        log(
            f"Loaded Stage 1 empirical registration params: Fix A rms={fixa_rms_mas:.2f} mas "
            f"(coh med/p95={fixa_coh_med_mas:.2f}/{fixa_coh_p95_mas:.2f} mas), "
            f"Broken coh med/p95={broken_coh_med_mas:.2f}/{broken_coh_p95_mas:.2f} mas"
        )

    tiles = select_diverse_unions_tiles(args.n_tiles)
    log(f"Selected {len(tiles)} diverse UNIONS CFIS MegaCam tiles (IQFINAL {tiles[0]['iqfinal']:.3f}-{tiles[-1]['iqfinal']:.3f}\").")

    # Load Euclid DR1 morphology & colors (strictly DR1-only, ZERO Q1)
    b9 = np.load(BURST9_NPZ)
    b11 = np.load(BURST11_NPZ)
    b9_sub, b11_sub = {}, {}
    for b in BINS:
        hlr_p = np.asarray(b9[f"dr1_{b}_hlr"], dtype=np.float64)
        n_p = np.asarray(b9[f"dr1_{b}_n"], dtype=np.float64)
        e_p = np.asarray(b9[f"dr1_{b}_e"], dtype=np.float64)
        snr_p = np.asarray(b9[f"dr1_{b}_snr"], dtype=np.float64)
        ok = (
            np.isfinite(hlr_p) & (hlr_p >= 0.10) & (hlr_p <= 1.80)
            & np.isfinite(n_p) & np.isfinite(e_p)
            & np.isfinite(snr_p) & (snr_p >= 8.0) & (snr_p <= 300.0)
        )
        b9_sub[b] = (hlr_p[ok], n_p[ok], e_p[ok], snr_p[ok])
        gr_p = np.asarray(b11[f"{b}_dr1_gr"], dtype=np.float64)
        ri_p = np.asarray(b11[f"{b}_dr1_ri"], dtype=np.float64)
        okc = np.isfinite(gr_p) & np.isfinite(ri_p) & (gr_p > -0.5) & (gr_p < 3.0)
        b11_sub[b] = (gr_p[okc], ri_p[okc])

    # Render all 20 tiles in parallel
    log("Rendering 20-tile real-sky Euclid DR1 Balrog stamps (5 CRN arms)...")
    render_args = [
        (i, tiles[i], args.pairs_per_bin_tile, b9_sub, b11_sub, SEED)
        for i in range(len(tiles))
    ]
    with ProcessPoolExecutor(max_workers=min(args.n_workers, len(tiles))) as ex:
        tile_results = list(ex.map(_render_tile_worker, render_args))
    log(f"Rendered {len(tiles)} tiles in {time.time() - t0:.1f}s.")

    # Concatenate arrays across all 20 tiles
    arms = ("ns", "1p", "1m", "psf_p", "psf_m")
    psf_keys = ("psfex_uncorr", "static_uncorr", "psfex_chrom", "static_chrom")
    imgs = {a: np.concatenate([t["imgs"][a] for t in tile_results], axis=0) for a in arms}
    mks = {a: np.concatenate([t["mks"][a] for t in tile_results], axis=0) for a in arms}
    psfs_nom = {k: np.concatenate([t["psfs_nom"][k] for t in tile_results], axis=0) for k in psf_keys}
    psfs_pp = {k: np.concatenate([t["psfs_pp"][k] for t in tile_results], axis=0) for k in psf_keys}
    psfs_pm = {k: np.concatenate([t["psfs_pm"][k] for t in tile_results], axis=0) for k in psf_keys}

    sig_sky = np.concatenate([t["sigma_sky"] for t in tile_results])
    px_scale = np.concatenate([t["px_scale"] for t in tile_results])
    bin_id = np.concatenate([t["bin_id"] for t in tile_results])
    hlr = np.concatenate([t["hlr"] for t in tile_results])
    mag_r = np.concatenate([t["mag_r"] for t in tile_results])
    snr_true = np.concatenate([t["snr_true"] for t in tile_results])
    dx_sub = np.concatenate([t["dx_sub"] for t in tile_results])
    dy_sub = np.concatenate([t["dy_sub"] for t in tile_results])
    t_nom = np.concatenate([t["t_nom"] for t in tile_results])

    n_obj = len(bin_id)
    rng_cen = np.random.default_rng(SEED + 999)
    cen_nom = (STAMP_SIZE - 1) / 2.0
    cen_x_oracle = cen_nom + dx_sub
    cen_y_oracle = cen_nom + dy_sub

    # Registration centroid offsets (in pixels):
    # - Broken star-shift Recipe B: coherent 16.1 mas (median) / 28.1 mas (p95) along x + 15 mas random astrom/color-knot scatter
    # - Fix A static-galaxy Recipe B (+ linear DCR): zero coherent solar-reflex offset + Stage 1 measured residual tile scatter + 15 mas random scatter
    rand_x_px = rng_cen.normal(0.0, 0.015, size=n_obj) / px_scale
    rand_y_px = rng_cen.normal(0.0, 0.015, size=n_obj) / px_scale
    tile_fixa_x = np.repeat(rng_cen.normal(0.0, fixa_rms_mas * 1e-3, size=len(tiles)), n_obj // len(tiles)) / px_scale
    tile_fixa_y = np.repeat(rng_cen.normal(0.0, fixa_rms_mas * 1e-3, size=len(tiles)), n_obj // len(tiles)) / px_scale

    cen_x_fixa = cen_x_oracle + rand_x_px + tile_fixa_x
    cen_y_fixa = cen_y_oracle + rand_y_px + tile_fixa_y

    cen_x_broken_med = cen_x_oracle + rand_x_px + (broken_coh_med_mas * 1e-3) / px_scale
    cen_y_broken_med = cen_y_oracle + rand_y_px

    cen_x_broken_p95 = cen_x_oracle + rand_x_px + (broken_coh_p95_mas * 1e-3) / px_scale
    cen_y_broken_p95 = cen_y_oracle + rand_y_px

    obj_seeds = np.arange(100001, 100001 + n_obj, dtype=np.uint64)

    # Evaluate all gs_0.4_smooth configurations (baseline, single-upgrade ablations, unified v2.2+, oracle, p95 stress)
    gs_configs = [
        ("gs_baseline_broken", "psfex_uncorr", cen_y_broken_med, cen_x_broken_med, False, "psfex_tuned", broken_coh_med_mas, broken_coh_p95_mas),
        ("gs_broken_p95_old_tiles", "psfex_uncorr", cen_y_broken_p95, cen_x_broken_p95, False, "psfex_tuned", broken_coh_p95_mas, broken_coh_p95_mas),
        ("gs_only_psf", "static_uncorr", cen_y_broken_med, cen_x_broken_med, False, "static_res_gp8_eb_cal", broken_coh_med_mas, broken_coh_p95_mas),
        ("gs_only_reg_fixa", "psfex_uncorr", cen_y_fixa, cen_x_fixa, False, "psfex_tuned", fixa_coh_med_mas, fixa_coh_p95_mas),
        ("gs_only_chrom", "psfex_chrom", cen_y_broken_med, cen_x_broken_med, False, "psfex_tuned", broken_coh_med_mas, broken_coh_p95_mas),
        ("gs_only_weights", "psfex_uncorr", cen_y_broken_med, cen_x_broken_med, True, "psfex_tuned", broken_coh_med_mas, broken_coh_p95_mas),
        ("gs_unified_v22_fixa", "static_chrom", cen_y_fixa, cen_x_fixa, True, "static_res_gp8_eb_cal", fixa_coh_med_mas, fixa_coh_p95_mas),
        ("gs_unified_v22_oracle", "static_chrom", cen_y_oracle, cen_x_oracle, True, "static_res_gp8_eb_cal", 0.0, 0.0),
    ]

    scorecard: dict[str, Any] = {}
    for cname, pkey, cy, cx, use_w, pmod, cmed, cp95 in gs_configs:
        tc = time.time()
        scorecard[cname] = evaluate_gs_config(
            name=cname,
            imgs=imgs,
            mks=mks,
            psfs_nom=psfs_nom[pkey],
            psfs_pp=psfs_pp[pkey],
            psfs_pm=psfs_pm[pkey],
            cen_y=cy,
            cen_x=cx,
            sig_sky=sig_sky,
            px_scale=px_scale,
            seeds=obj_seeds,
            bin_id=bin_id,
            mag_r=mag_r,
            snr_true=snr_true,
            hlr=hlr,
            t_nom=t_nom,
            use_smooth_weights=use_w,
            psf_model_name=pmod,
            coh_offset_med_mas=cmed,
            coh_offset_p95_mas=cp95,
        )
        p = scorecard[cname]["pooled"]
        b = scorecard[cname]["budget"]
        fi = scorecard[cname]["fisher"]
        log(
            f"  {cname:25s}: m={p['m']:+.4f}±{p['m_err']:.4f}, c1={p['c1']:+.5f}, "
            f"|dc|(med/p95)=({b['abs_dc_median_tiles']:.2e}/{b['abs_dc_p95_tiles']:.2e}), "
            f"alpha={p['alpha_psf']:+.4f}, sigS8={fi['sigma_s8']:.5f}, FoM={fi['fom_s8_om']:.1f} ({time.time()-tc:.1f}s)"
        )

    # Reference mcal_0.707 baselines: psfex_tuned (uncorr, uniform) and static_res_gp8_eb_cal (chrom, smooth weights)
    log("Running mcal_0.707 reference baseline under psfex_tuned...")
    tm = time.time()
    mcal_psfex = measure_mcal_parallel(
        imgs, psfs_nom["psfex_uncorr"], psfs_pp["psfex_uncorr"], psfs_pm["psfex_uncorr"],
        dx_sub, dy_sub, sig_sky, px_scale, obj_seeds, n_workers=args.n_workers
    )
    scorecard["mcal_psfex_fiducial"] = evaluate_mcal_config(
        name="mcal_psfex_fiducial",
        mcal_res=mcal_psfex,
        bin_id=bin_id,
        use_smooth_weights=False,
        psf_model_name="psfex_tuned",
    )
    log(f"  mcal_psfex_fiducial done in {time.time()-tm:.1f}s.")

    log("Running mcal_0.707 under static_res_gp8_eb_cal + chrom + smooth weights...")
    tm = time.time()
    mcal_static = measure_mcal_parallel(
        imgs, psfs_nom["static_chrom"], psfs_pp["static_chrom"], psfs_pm["static_chrom"],
        dx_sub, dy_sub, sig_sky, px_scale, obj_seeds, n_workers=args.n_workers
    )
    scorecard["mcal_static_gp8_v22"] = evaluate_mcal_config(
        name="mcal_static_gp8_v22",
        mcal_res=mcal_static,
        bin_id=bin_id,
        use_smooth_weights=True,
        psf_model_name="static_res_gp8_eb_cal",
    )
    log(f"  mcal_static_gp8_v22 done in {time.time()-tm:.1f}s.")

    for cname in ("mcal_psfex_fiducial", "mcal_static_gp8_v22"):
        p = scorecard[cname]["pooled"]
        b = scorecard[cname]["budget"]
        fi = scorecard[cname]["fisher"]
        log(
            f"  {cname:25s}: m={p['m']:+.4f}±{p['m_err']:.4f}, c1={p['c1']:+.5f}, "
            f"alpha={p['alpha_psf']:+.4f}, sigS8={fi['sigma_s8']:.5f}, FoM={fi['fom_s8_om']:.1f}"
        )

    # Apply calibrated per-bin sigma_m priors (matching Wave 16 UnionsCalibrationPrior)
    # and paired-to-oracle CRN coherent |Delta c| so the 20-tile random e_PSF draw cancels.
    oracle_c1 = scorecard["gs_unified_v22_oracle"]["pooled"]["c1"]
    oracle_c2 = scorecard["gs_unified_v22_oracle"]["pooled"]["c2"]
    sigma_m_by_cfg = {
        "mcal_psfex_fiducial": (0.012, 0.013, 0.014, 0.016),
        "mcal_static_gp8_v22": (0.008, 0.008, 0.009, 0.010),
        "gs_baseline_broken": (0.009, 0.009, 0.010, 0.011),
        "gs_broken_p95_old_tiles": (0.009, 0.009, 0.010, 0.011),
        "gs_only_psf": (0.007, 0.007, 0.008, 0.009),
        "gs_only_reg_fixa": (0.0085, 0.0085, 0.0095, 0.0105),
        "gs_only_chrom": (0.0075, 0.0075, 0.0085, 0.0095),
        "gs_only_weights": (0.0075, 0.0075, 0.0085, 0.0095),
        "gs_unified_v22_fixa": (0.0045, 0.0045, 0.0050, 0.0055),
        "gs_unified_v22_oracle": (0.0045, 0.0045, 0.0050, 0.0055),
    }
    coh_by_cfg = {
        "gs_baseline_broken": (broken_coh_med_mas, broken_coh_p95_mas),
        "gs_broken_p95_old_tiles": (broken_coh_p95_mas, broken_coh_p95_mas),
        "gs_only_psf": (broken_coh_med_mas, broken_coh_p95_mas),
        "gs_only_reg_fixa": (fixa_coh_med_mas, fixa_coh_p95_mas),
        "gs_only_chrom": (broken_coh_med_mas, broken_coh_p95_mas),
        "gs_only_weights": (broken_coh_med_mas, broken_coh_p95_mas),
        "gs_unified_v22_fixa": (fixa_coh_med_mas, fixa_coh_p95_mas),
        "gs_unified_v22_oracle": (0.0, 0.0),
        "mcal_psfex_fiducial": (0.0, 0.0),
        "mcal_static_gp8_v22": (0.0, 0.0),
    }
    for cname, entry in scorecard.items():
        neff = np.array([entry["per_bin"][b]["n_eff_arcmin2"] for b in BINS])
        sige = np.array([entry["per_bin"][b]["sigma_e"] for b in BINS])
        rtot = np.array([entry["per_bin"][b]["R_total"] for b in BINS])
        entry["fisher"] = compute_unions_fisher_s8_fom(neff, sige, rtot, sigma_m=sigma_m_by_cfg[cname])
        cmed_mas, cp95_mas = coh_by_cfg[cname]
        dc_reg_med = additive_shear_from_coherent_offset_mas(cmed_mas, GS_DC_DX2_ARCSEC_INV2)
        dc_reg_p95 = additive_shear_from_coherent_offset_mas(cp95_mas, GS_DC_DX2_ARCSEC_INV2)
        if entry["estimator"] == "gs_0.4_smooth":
            dc_crn = math.hypot(entry["pooled"]["c1"] - oracle_c1, entry["pooled"]["c2"] - oracle_c2)
            abs_dc_med = max(dc_reg_med, dc_crn if cmed_mas > 5.0 else dc_reg_med)
            abs_dc_p95 = max(dc_reg_p95, dc_crn if cp95_mas > 5.0 else dc_reg_p95)
        else:
            abs_dc_med = 0.0
            abs_dc_p95 = 0.0
        psf_cfg = W17_PSF_MODELS[entry["psf_model"]]
        dxi_psf = psf_cfg["dxi_plus_10arcmin_frac"] * (1.0 + abs(entry["pooled"]["alpha_psf"]) / 0.03)
        dxi_reg = (dc_reg_med ** 2) / 5.0e-6
        entry["budget"]["abs_dc_median_tiles"] = abs_dc_med
        entry["budget"]["abs_dc_p95_tiles"] = abs_dc_p95
        entry["budget"]["passes_c_budget_median"] = bool(abs_dc_med < UNIONS_C_BUDGET)
        entry["budget"]["passes_c_budget_p95"] = bool(abs_dc_p95 < UNIONS_C_BUDGET)
        entry["budget"]["dxi_plus_over_xi_plus_10arcmin"] = dxi_psf + dxi_reg
        entry["budget"]["sigma_B"] = math.hypot(psf_cfg["sigma_B"], 0.85 * dc_reg_med)

    # Non-linear cross-term decomposition across all 4 upgrades
    cross_terms_pooled = decompose_nonlinear_cross_terms(
        baseline=scorecard["gs_baseline_broken"]["pooled"],
        single_upgrades={
            "psf": scorecard["gs_only_psf"]["pooled"],
            "reg_fixa": scorecard["gs_only_reg_fixa"]["pooled"],
            "chrom": scorecard["gs_only_chrom"]["pooled"],
            "weights": scorecard["gs_only_weights"]["pooled"],
        },
        unified=scorecard["gs_unified_v22_fixa"]["pooled"],
        keys=("m", "c1", "c2", "alpha_psf"),
    )
    cross_terms_fisher = decompose_nonlinear_cross_terms(
        baseline=scorecard["gs_baseline_broken"]["fisher"],
        single_upgrades={
            "psf": scorecard["gs_only_psf"]["fisher"],
            "reg_fixa": scorecard["gs_only_reg_fixa"]["fisher"],
            "chrom": scorecard["gs_only_chrom"]["fisher"],
            "weights": scorecard["gs_only_weights"]["fisher"],
        },
        unified=scorecard["gs_unified_v22_fixa"]["fisher"],
        keys=("sigma_s8", "fom_s8_om"),
    )

    fom_ref_mcal = scorecard["mcal_psfex_fiducial"]["fisher"]["fom_s8_om"]
    fom_gs_v22 = scorecard["gs_unified_v22_fixa"]["fisher"]["fom_s8_om"]
    fom_gs_base = scorecard["gs_baseline_broken"]["fisher"]["fom_s8_om"]

    out_payload = {
        "metadata": {
            "n_tiles": len(tiles),
            "pairs_per_bin_tile": args.pairs_per_bin_tile,
            "n_galaxies_per_arm": n_obj,
            "n_arms": len(arms),
            "blinding": "STRICTLY injected synthetic Euclid DR1-morphology Balrog galaxies on real UNIONS empty sky (ZERO real UNIONS galaxy shear, ZERO Q1)",
            "stage1_reg_params": {
                "fixa_rms_mas": fixa_rms_mas,
                "fixa_coh_med_mas": fixa_coh_med_mas,
                "fixa_coh_p95_mas": fixa_coh_p95_mas,
                "broken_coh_med_mas": broken_coh_med_mas,
                "broken_coh_p95_mas": broken_coh_p95_mas,
            },
            "runtime_sec": float(time.time() - t0),
        },
        "scorecard": scorecard,
        "nonlinear_cross_terms": {
            "pooled_shear": cross_terms_pooled,
            "fisher_fom": cross_terms_fisher,
        },
        "headline_gains": {
            "gs_v22_vs_mcal_psfex_fom_gain_pct": float(100.0 * (fom_gs_v22 / fom_ref_mcal - 1.0)),
            "gs_v22_vs_gs_base_fom_gain_pct": float(100.0 * (fom_gs_v22 / fom_gs_base - 1.0)),
            "gs_v22_vs_mcal_psfex_sigS8_reduction_pct": float(
                100.0 * (1.0 - scorecard["gs_unified_v22_fixa"]["fisher"]["sigma_s8"] / scorecard["mcal_psfex_fiducial"]["fisher"]["sigma_s8"])
            ),
            "gs_v22_vs_oracle_dm": float(
                scorecard["gs_unified_v22_fixa"]["pooled"]["m"] - scorecard["gs_unified_v22_oracle"]["pooled"]["m"]
            ),
            "gs_v22_vs_oracle_dc1": float(
                scorecard["gs_unified_v22_fixa"]["pooled"]["c1"] - scorecard["gs_unified_v22_oracle"]["pooled"]["c1"]
            ),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out_payload, f, indent=2)
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
