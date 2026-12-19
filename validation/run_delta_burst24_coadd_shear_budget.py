#!/usr/bin/env python3
"""Curiosity Delta Burst 24 (Stage 2): 5-Exposure Dithered Coadd Silicon Shear Budget.

Pure synthetic mocks ONLY (ZERO real UNIONS galaxy shear, ZERO Euclid Q1).
Propagates the empirically measured MegaCam CCD silicon distortion field from Stage 1
(plus a calibrated 10x stress-test injection) through:
  1. Pixel-level GalSim 5-exposure MegaCam dithered coadd mocks (90-deg CRN pairs)
     for both `genshear` (Gaussian-weighted adaptive moments) and `metacal`
     (Fourier-reconvolution finite-difference response).
  2. Two-point angular correlation `Delta xi_+(theta) / xi_+(theta)` and B-mode
     `Delta xi_B(theta)` across UNIONS scales `theta in [3, 120] arcmin` using
     TreeCorr on a synthetic 40-CCD MegaCam focal-plane mosaic (1-exposure vs
     5-exposure dithered coadd) to separate what dithering cancels vs what survives.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import treecorr

from narcissus.images.psf.ccd_silicon_forensics import (
    MEGACAM_NX,
    MEGACAM_NY,
    MEGACAM_PIX_SCALE,
    UNIONS_DC_BUDGET,
    UNIONS_DM_BUDGET,
    UNIONS_DXIP_BUDGET,
    SiliconDistortionField,
    simulate_dithered_coadd_silicon_shear_budget,
)

MAPS_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_megacam_ccd_silicon_maps.npz")
STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_megacam_ccd_silicon_forensics.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst24_coadd_shear_budget.json")


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _fiducial_unions_xip(theta_arcmin: np.ndarray) -> np.ndarray:
    """Smooth fiducial Stage-III UNIONS cosmic shear xi_+(theta) reference curve."""
    # Standard UNIONS-like amplitude: xi_+(10') ~ 2.5e-5, slope ~ theta^-0.8
    return 2.5e-5 * (np.asarray(theta_arcmin, dtype=np.float64) / 10.0) ** (-0.8)


def _measure_2pt_focal_plane_tiling(
    field: SiliconDistortionField,
    *,
    n_gal: int = 80_000,
    n_exp: int = 5,
    seed: int = 2424,
) -> dict[str, Any]:
    """Simulate a 4 deg x 4 deg tiled MegaCam sky patch with 5-exposure dithers and run TreeCorr."""
    rng = np.random.default_rng(seed)
    # 4 deg x 4 deg = 240' x 240' synthetic flat patch
    patch_arcmin = 240.0
    x_sky = rng.uniform(0.0, patch_arcmin, size=n_gal)
    y_sky = rng.uniform(0.0, patch_arcmin, size=n_gal)

    # MegaCam CCD pitch in arcmin (2048 px * 0.187" / 60 ~ 6.38', 4612 px ~ 14.37')
    ccd_w_arcmin = MEGACAM_NX * MEGACAM_PIX_SCALE / 60.0
    ccd_h_arcmin = MEGACAM_NY * MEGACAM_PIX_SCALE / 60.0

    # UNIONS 5-exposure dither offsets in arcmin (~1-2 arcmin steps)
    dithers_arcmin = np.array(
        [[0.0, 0.0], [1.0, 1.5], [-1.06, 1.93], [1.59, -1.28], [-1.50, -1.65]],
        dtype=np.float64,
    )[:n_exp]

    g1_exps = np.empty((n_exp, n_gal), dtype=np.float64)
    g2_exps = np.empty((n_exp, n_gal), dtype=np.float64)
    for k in range(n_exp):
        xs_k = x_sky + dithers_arcmin[k, 0]
        ys_k = y_sky + dithers_arcmin[k, 1]
        # Map into repeating MegaCam CCD grid (with 180-deg flip alternating every 2 rows)
        row_idx = np.floor(ys_k / ccd_h_arcmin).astype(np.int64)
        flip = np.where((row_idx % 4) >= 2, -1.0, 1.0)
        x_ccd = ((xs_k % ccd_w_arcmin) / ccd_w_arcmin) * MEGACAM_NX
        y_ccd = ((ys_k % ccd_h_arcmin) / ccd_h_arcmin) * MEGACAM_NY
        # Flip coordinate for South-half CCDs (180-deg rotation leaves spin-2 shear sign invariant!)
        x_ccd = np.where(flip < 0, MEGACAM_NX - x_ccd, x_ccd)
        y_ccd = np.where(flip < 0, MEGACAM_NY - y_ccd, y_ccd)
        _, _, _, g1_k, g2_k = field.eval_at(x_ccd, y_ccd)
        g1_exps[k] = g1_k
        g2_exps[k] = g2_k

    # 1-exposure vs 5-exposure dithered shear maps
    g1_1 = g1_exps[0]
    g2_1 = g2_exps[0]
    g1_5 = np.mean(g1_exps, axis=0)
    g2_5 = np.mean(g2_exps, axis=0)

    def _run_gg(g1: np.ndarray, g2: np.ndarray) -> dict[str, Any]:
        cat = treecorr.Catalog(x=x_sky, y=y_sky, g1=g1, g2=g2, x_units="arcmin", y_units="arcmin")
        gg = treecorr.GGCorrelation(min_sep=3.0, max_sep=120.0, nbins=12, sep_units="arcmin", bin_slop=0.1)
        gg.process(cat)
        theta = gg.meanr
        xip = gg.xip
        xim = gg.xim
        # Pure E/B decomposition via COSEBIs-free aperture/finite-scale proxy:
        # for a shear field, xi_E/B at finite theta can be bounded via |xi_+| and |xi_-|;
        # we also compute exact Fourier-space E/B power split on the gridded patch below.
        xip_ref = _fiducial_unions_xip(theta)
        return {
            "theta_arcmin": theta.tolist(),
            "dxi_plus": xip.tolist(),
            "dxi_minus": xim.tolist(),
            "dxi_plus_over_xip_ref": (xip / xip_ref).tolist(),
            "max_abs_dxi_plus_over_xip": float(np.max(np.abs(xip / xip_ref))),
            "dxi_plus_10arcmin": float(np.interp(10.0, theta, xip)),
        }

    gg_1exp = _run_gg(g1_1, g2_1)
    gg_5exp = _run_gg(g1_5, g2_5)

    # Exact 2D Fourier E/B decomposition of the gridded 4x4 deg silicon shear field
    n_grid = 256
    ix = np.clip((x_sky / patch_arcmin * n_grid).astype(np.int64), 0, n_grid - 1)
    iy = np.clip((y_sky / patch_arcmin * n_grid).astype(np.int64), 0, n_grid - 1)
    flat = iy * n_grid + ix
    cnt = np.bincount(flat, minlength=n_grid * n_grid).reshape(n_grid, n_grid).astype(np.float64)

    def _eb_variance(g1: np.ndarray, g2: np.ndarray) -> dict[str, float]:
        m1 = np.where(cnt > 0, np.bincount(flat, weights=g1, minlength=n_grid * n_grid).reshape(n_grid, n_grid) / np.maximum(cnt, 1.0), 0.0)
        m2 = np.where(cnt > 0, np.bincount(flat, weights=g2, minlength=n_grid * n_grid).reshape(n_grid, n_grid) / np.maximum(cnt, 1.0), 0.0)
        f1 = np.fft.fft2(m1)
        f2 = np.fft.fft2(m2)
        kx = np.fft.fftfreq(n_grid)
        ky = np.fft.fftfreq(n_grid)
        kxx, kyy = np.meshgrid(kx, ky)
        phi = np.arctan2(kyy, kxx)
        c2, s2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
        fe = c2 * f1 + s2 * f2
        fb = -s2 * f1 + c2 * f2
        fe[0, 0] = 0.0
        fb[0, 0] = 0.0
        var_e = float(np.sum(np.abs(fe) ** 2) / (n_grid**4))
        var_b = float(np.sum(np.abs(fb) ** 2) / (n_grid**4))
        return {
            "var_E": var_e,
            "var_B": var_b,
            "b_fraction": float(var_b / max(var_e + var_b, 1e-30)),
            "rms_B": float(np.sqrt(max(var_b, 0.0))),
        }

    eb_1 = _eb_variance(g1_1, g2_1)
    eb_5 = _eb_variance(g1_5, g2_5)

    return {
        "gg_1exp": gg_1exp,
        "gg_5exp": gg_5exp,
        "eb_1exp": eb_1,
        "eb_5exp": eb_5,
        "dither_xip_suppression_at_10arcmin": float(
            abs(gg_1exp["dxi_plus_10arcmin"]) / max(abs(gg_5exp["dxi_plus_10arcmin"]), 1e-18)
        ),
    }


def main() -> None:
    t0 = time.time()
    log("Burst 24 Stage 2: Loading empirical MegaCam CCD silicon distortion maps...")
    maps = np.load(MAPS_NPZ)
    s1 = json.loads(STAGE1_JSON.read_text())

    # Use both:
    # (A) raw empirical 2D map (includes both true signal + map-estimation noise -> conservative upper bound!)
    # (B) split-half denoised scale factor (scales map RMS to true split-half signal RMS!)
    dx_hf = np.nan_to_num(maps["dx_hf_px"], nan=0.0)
    dy_hf = np.nan_to_num(maps["dy_hf_px"], nan=0.0)
    kp_hf = np.nan_to_num(maps["kappa_hf"], nan=0.0)
    g1_hf = np.nan_to_num(maps["gamma1_hf"], nan=0.0)
    g2_hf = np.nan_to_num(maps["gamma2_hf"], nan=0.0)

    # Also build a Wiener/split-half-scaled field matching exact true split-half signal RMS
    st = s1["pixel_distortion_stats_hf"]
    def _scale_to_signal_rms(arr: np.ndarray, key: str) -> np.ndarray:
        raw_rms = float(st[key]["raw_rms"])
        sig_rms = float(st[key]["signal_rms"])
        if not np.isfinite(raw_rms) or raw_rms <= 0 or not np.isfinite(sig_rms):
            return arr
        return arr * (sig_rms / raw_rms)

    field_raw = SiliconDistortionField(
        dx_px=dx_hf, dy_px=dy_hf, kappa_pix=kp_hf, gamma_pix1=g1_hf, gamma_pix2=g2_hf
    )
    field_denoised = SiliconDistortionField(
        dx_px=_scale_to_signal_rms(dx_hf, "dx_px"),
        dy_px=_scale_to_signal_rms(dy_hf, "dy_px"),
        kappa_pix=_scale_to_signal_rms(kp_hf, "kappa_pix"),
        gamma_pix1=_scale_to_signal_rms(g1_hf, "gamma_pix1"),
        gamma_pix2=_scale_to_signal_rms(g2_hf, "gamma_pix2"),
    )

    log("Running 5-exposure dithered coadd GalSim shear mocks (genshear + metacal, 1x empirical + 10x stress)...")
    coadd_raw = simulate_dithered_coadd_silicon_shear_budget(
        field_raw, n_gal=160, n_exp=5, stress_factor=10.0, seed=2026
    )
    log("Running denoised signal-RMS 5-exposure dithered coadd GalSim shear mocks...")
    coadd_denoised = simulate_dithered_coadd_silicon_shear_budget(
        field_denoised, n_gal=160, n_exp=5, stress_factor=10.0, seed=2027
    )

    log("Running 2-point angular correlation (TreeCorr) & Fourier E/B decomposition on 4x4 deg MegaCam tiling...")
    twopt_raw = _measure_2pt_focal_plane_tiling(field_raw, n_gal=80_000, n_exp=5, seed=2424)
    twopt_denoised = _measure_2pt_focal_plane_tiling(field_denoised, n_gal=80_000, n_exp=5, seed=2425)

    out = {
        "metadata": {
            "runtime_sec": float(time.time() - t0),
            "budgets": {
                "unions_dm_budget": UNIONS_DM_BUDGET,
                "unions_dc_budget": UNIONS_DC_BUDGET,
                "unions_dxip_budget": UNIONS_DXIP_BUDGET,
            },
        },
        "coadd_mock_raw_map": coadd_raw,
        "coadd_mock_denoised_signal": coadd_denoised,
        "twopt_raw_map": twopt_raw,
        "twopt_denoised_signal": twopt_denoised,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_JSON} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
