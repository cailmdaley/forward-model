#!/usr/bin/env python3
"""Curiosity Delta Burst 16 — Stage 1: Real UNIONS CFIS MegaCam Coadd 2D Sky-Noise
Power Spectrum `P_noise(k_x, k_y)`, Spatial Autocorrelation `xi_noise(dx, dy)`,
Effective Variance Ratio `sigma_eff^2 / sigma_white^2`, WCS Tangent-Plane Jacobian
Shear Census, and Real Empty-Sky Stamp Harvest.

HARD BLINDING WALL:
  Strictly object-masked empty sky patches and coadd WCS headers ONLY.
  ZERO real UNIONS galaxy shear (`e1`, `e2`) is ever loaded, computed, or logged.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy import stats

from narcissus.images.psf.coadd_correlated_noise_forensics import (
    compute_effective_noise_variance_ratio,
    compute_wcs_tangent_jacobian_shear,
    extract_empty_sky_patches,
    measure_2d_noise_power_and_acf,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
FUNPACK = "/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v4/Compiler/gcccore/cfitsio/4.5.0/bin/funpack"

N_TILES = 24
PATCH_SIZE = 64
N_PATCHES_PER_TILE = 160
STAMP_SIZE = 63
N_STAMPS_PER_TILE = 160


def log(msg: str) -> None:
    print(f"[Burst 16 Stage 1] {msg}", flush=True)


def select_diverse_tiles_by_dec(n_tiles: int = N_TILES) -> list[dict[str, Any]]:
    """Select N diverse real UNIONS CFIS tiles spanning declination (CRVAL2) and IQFINAL."""
    img_paths = sorted(TILE_DIR.glob("CFIS.*.r.fits"))
    cands: list[dict[str, Any]] = []
    for p in img_paths:
        wpath = p.with_name(p.name.replace(".r.fits", ".r.weight.fits.fz"))
        if not wpath.exists():
            continue
        try:
            h = fits.getheader(p)
            iq = float(h.get("IQFINAL", np.nan))
            ra = float(h.get("CRVAL1", np.nan))
            dec = float(h.get("CRVAL2", np.nan))
            if not (np.isfinite(iq) and 0.45 <= iq <= 1.05 and np.isfinite(ra) and np.isfinite(dec)):
                continue
            hist = [str(x) for x in h.get("HISTORY", [])]
            exps = []
            for line in hist:
                m = re.search(r"(\d{6,7})p\.fits", line)
                if m:
                    exps.append(m.group(1))
            if len(exps) < 3:
                continue
            cands.append({
                "tile": p.name.replace(".r.fits", ""),
                "img_path": str(p),
                "wgt_path": str(wpath),
                "iqfinal": iq,
                "ra": ra,
                "dec": dec,
                "n_exps": len(exps),
                "resampt1": str(h.get("RESAMPT1", "UNKNOWN")),
                "combinet": str(h.get("COMBINET", "UNKNOWN")),
                "gain": float(h.get("GAIN", np.nan)),
            })
        except Exception:
            continue

    # Stratify by declination so we get maximal lever arm on Dec & tangent-plane projection
    cands.sort(key=lambda d: (d["dec"], d["iqfinal"], d["tile"]))
    if len(cands) <= n_tiles:
        return cands
    idx = np.linspace(0, len(cands) - 1, n_tiles, dtype=int)
    return [cands[i] for i in idx]


def _process_one_tile(args: tuple[int, dict[str, Any], str]) -> dict[str, Any]:
    """Extract empty sky patches, measure 2D P_noise(kx, ky) & ACF, and harvest 63x63 sky stamps."""
    os.environ["OMP_NUM_THREADS"] = "1"
    tile_idx, info, tmpdir = args
    tile_name = info["tile"]
    img_path = info["img_path"]
    wgt_fz = info["wgt_path"]
    wgt_tmp = os.path.join(tmpdir, f"{tile_name}.weight.fits")

    t0 = time.time()
    try:
        subprocess.run([FUNPACK, "-O", wgt_tmp, wgt_fz], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with fits.open(img_path, memmap=False) as hdul:
            header = hdul[0].header
            img = np.asarray(hdul[0].data, dtype=np.float32)
        with fits.open(wgt_tmp, memmap=False) as hdul_w:
            w_data = hdul_w[0].data
            if w_data is None and len(hdul_w) > 1:
                w_data = hdul_w[1].data
            wgt = np.asarray(w_data, dtype=np.float32)
    finally:
        if os.path.exists(wgt_tmp):
            os.remove(wgt_tmp)

    wcs_sum = compute_wcs_tangent_jacobian_shear(header, n_grid=5)

    # 1. Extract 64x64 strictly empty sky patches for high-resolution 2D P_noise(kx, ky)
    patches, meta = extract_empty_sky_patches(
        img,
        wgt,
        patch_size=PATCH_SIZE,
        n_patches=N_PATCHES_PER_TILE,
        detect_sigma=4.0,
        smooth_sigma_px=1.5,
        dilate_radius_px=6,
        min_source_pixels=4,
        max_weight_rel_spread=0.06,
        max_abs_pixel_sigma=5.0,
        border_margin_px=128,
        seed=20261216 + tile_idx * 97,
    )
    if patches.shape[0] < 16:
        # Slightly relax weight spread only if tile has heavy dither fragmentation
        patches, meta = extract_empty_sky_patches(
            img,
            wgt,
            patch_size=PATCH_SIZE,
            n_patches=N_PATCHES_PER_TILE,
            detect_sigma=4.2,
            smooth_sigma_px=1.5,
            dilate_radius_px=5,
            min_source_pixels=4,
            max_weight_rel_spread=0.12,
            max_abs_pixel_sigma=5.5,
            border_margin_px=128,
            seed=20261216 + tile_idx * 97,
        )

    res = measure_2d_noise_power_and_acf(patches, max_lag=4, apodize=True, n_radial_bins=24)
    eff_ref = compute_effective_noise_variance_ratio(res.p2d_ratio, psf_fwhm_arcsec=0.70)
    eff_tile = compute_effective_noise_variance_ratio(res.p2d_ratio, psf_fwhm_arcsec=info["iqfinal"])

    # Weight-map sigma vs empirical single-pixel sigma ratio
    wgt_sigs = np.asarray(meta["patch_wgt_sigma"], dtype=np.float64)
    wgt_sig_med = float(np.median(wgt_sigs)) if wgt_sigs.size > 0 else float("nan")
    wgt_vs_pix_var_ratio = float((wgt_sig_med ** 2) / max(res.sigma_pix_var, 1e-30))

    # Split into high-weight (N_exp ≈ 5) vs lower-weight interior patches if available
    w_meds = np.asarray(meta["patch_wgt_med"], dtype=np.float64)
    w_tile_med = float(meta["tile_median_weight"])
    hi_mask = w_meds >= 0.92 * w_tile_med
    lo_mask = w_meds < 0.88 * w_tile_med
    hi_stats = None
    lo_stats = None
    if int(np.sum(hi_mask)) >= 8:
        r_hi = measure_2d_noise_power_and_acf(patches[hi_mask], max_lag=2, apodize=True)
        hi_stats = {
            "n_patches": int(r_hi.n_patches),
            "p_lowk_ratio": float(r_hi.p_lowk_ratio),
            "rho_10": float(r_hi.rho_10),
            "rho_01": float(r_hi.rho_01),
            "e_noise_1": float(r_hi.e_noise_1),
            "e_noise_1_midk": float(r_hi.e_noise_1_midk),
        }
    if int(np.sum(lo_mask)) >= 6:
        r_lo = measure_2d_noise_power_and_acf(patches[lo_mask], max_lag=2, apodize=True)
        lo_stats = {
            "n_patches": int(r_lo.n_patches),
            "p_lowk_ratio": float(r_lo.p_lowk_ratio),
            "rho_10": float(r_lo.rho_10),
            "rho_01": float(r_lo.rho_01),
            "e_noise_1": float(r_lo.e_noise_1),
            "e_noise_1_midk": float(r_lo.e_noise_1_midk),
        }

    # 2. Harvest strictly source-free 63x63 empty sky stamps for Stage 2 real-sky mock injection
    stamps, smeta = extract_empty_sky_patches(
        img,
        wgt,
        patch_size=STAMP_SIZE,
        n_patches=N_STAMPS_PER_TILE,
        detect_sigma=4.0,
        smooth_sigma_px=1.5,
        dilate_radius_px=5,
        min_source_pixels=4,
        max_weight_rel_spread=0.08,
        max_abs_pixel_sigma=5.0,
        border_margin_px=128,
        seed=20269999 + tile_idx * 131,
    )

    dt = time.time() - t0
    return {
        "tile_idx": tile_idx,
        "tile": tile_name,
        "ra": info["ra"],
        "dec": info["dec"],
        "iqfinal": info["iqfinal"],
        "n_exps": info["n_exps"],
        "resampt1": info["resampt1"],
        "combinet": info["combinet"],
        "elapsed_s": float(dt),
        "n_patches": int(res.n_patches),
        "sigma_pix": float(res.sigma_pix),
        "sigma_wgt_med": wgt_sig_med,
        "wgt_vs_pix_var_ratio": wgt_vs_pix_var_ratio,
        "p_lowk_ratio": float(res.p_lowk_ratio),
        "p_highk_ratio": float(res.p_highk_ratio),
        "rho_10": float(res.rho_10),
        "rho_01": float(res.rho_01),
        "rho_11": float(res.rho_11),
        "rho_m11": float(res.rho_m11),
        "rho_20": float(res.rho_20),
        "rho_02": float(res.rho_02),
        "e_noise_1": float(res.e_noise_1),
        "e_noise_2": float(res.e_noise_2),
        "e_noise_1_midk": float(res.e_noise_1_midk),
        "e_noise_2_midk": float(res.e_noise_2_midk),
        "skewness": float(res.skewness),
        "excess_kurtosis": float(res.excess_kurtosis),
        "eff_ref_0p70": {
            "gs_moment_b_ratio": float(eff_ref.gs_moment_b_ratio),
            "gs_moment_a1_ratio": float(eff_ref.gs_moment_a1_ratio),
            "gs_moment_a2_ratio": float(eff_ref.gs_moment_a2_ratio),
            "gs_flux_ratio": float(eff_ref.gs_flux_ratio),
            "gs_aniso_a1_vs_a2": float(eff_ref.gs_aniso_a1_vs_a2),
            "mcal_aperture_ratio": float(eff_ref.mcal_aperture_ratio),
            "mcal_reconv_ratio": float(eff_ref.mcal_reconv_ratio),
            "mcal_aniso_x_vs_y": float(eff_ref.mcal_aniso_x_vs_y),
        },
        "eff_tile_iq": {
            "gs_moment_b_ratio": float(eff_tile.gs_moment_b_ratio),
            "gs_flux_ratio": float(eff_tile.gs_flux_ratio),
            "mcal_aperture_ratio": float(eff_tile.mcal_aperture_ratio),
            "mcal_reconv_ratio": float(eff_tile.mcal_reconv_ratio),
        },
        "wcs": {
            "pixel_scale_center_arcsec": float(wcs_sum.pixel_scale_center_arcsec),
            "pixel_scale_rms_frac": float(wcs_sum.pixel_scale_rms_frac),
            "g1_center": float(wcs_sum.g1_center),
            "g2_center": float(wcs_sum.g2_center),
            "g1_corner_max_abs": float(wcs_sum.g1_corner_max_abs),
            "g2_corner_max_abs": float(wcs_sum.g2_corner_max_abs),
            "g_tot_corner_max": float(wcs_sum.g_tot_corner_max),
            "kappa_corner_max_abs": float(wcs_sum.kappa_corner_max_abs),
            "has_sip_or_pv": bool(wcs_sum.has_sip_or_pv),
        },
        "hi_weight_subset": hi_stats,
        "lo_weight_subset": lo_stats,
        "p2d_ratio": res.p2d_ratio.astype(np.float32),
        "p_radial_ratio": res.p_radial_ratio.astype(np.float64),
        "k_radial_bins": res.k_radial_bins.astype(np.float64),
        "acf_2d": res.acf_2d.astype(np.float64),
        "acf_lags": res.acf_lags.astype(np.int32),
        "stamps": stamps.astype(np.float32),
        "stamp_wgt_sigma": np.asarray(smeta["patch_wgt_sigma"], dtype=np.float32),
    }


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmpdir = os.environ.get("SLURM_TMPDIR", "/tmp")
    n_workers = min(12, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))))

    tiles = select_diverse_tiles_by_dec(N_TILES)
    log(
        f"Selected {len(tiles)} diverse real UNIONS CFIS tiles: "
        f"Dec=[{tiles[0]['dec']:.2f}, {tiles[-1]['dec']:.2f}] deg, "
        f"IQFINAL=[{min(t['iqfinal'] for t in tiles):.3f}, {max(t['iqfinal'] for t in tiles):.3f}]\""
    )

    tasks = [(i, t, tmpdir) for i, t in enumerate(tiles)]
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_process_one_tile, tasks):
            results.append(res)
            log(
                f"  {res['tile']} (Dec={res['dec']:.2f}, IQ={res['iqfinal']:.3f}\", N_exp={res['n_exps']}, "
                f"{res['n_patches']}p, {len(res['stamps'])}s): "
                f"P_lowk={res['p_lowk_ratio']:.3f}, rho10={res['rho_10']:+.4f}, rho01={res['rho_01']:+.4f}, "
                f"e_noise1={res['e_noise_1_midk']:+.4f}, gs_B_ratio={res['eff_ref_0p70']['gs_moment_b_ratio']:.3f}, "
                f"wgt/pix_var={res['wgt_vs_pix_var_ratio']:.3f} ({res['elapsed_s']:.1f}s)"
            )

    results.sort(key=lambda r: r["tile_idx"])

    # Aggregate 2D P_noise(kx, ky) and ACF across all tiles (weighted by n_patches)
    weights = np.array([r["n_patches"] for r in results], dtype=np.float64)
    p2d_stack = np.stack([r["p2d_ratio"].astype(np.float64) for r in results], axis=0)
    p2d_mean = np.average(p2d_stack, axis=0, weights=weights)
    p2d_mean /= float(np.mean(p2d_mean))

    # Build purely isotropic version by azimuthal binning/averaging of p2d_mean
    m = p2d_mean.shape[0]
    k1 = np.fft.fftshift(np.fft.fftfreq(m)) * (2.0 * np.pi)
    kxx, kyy = np.meshgrid(k1, k1)
    kr = np.hypot(kxx, kyy)
    kr_flat = kr.ravel()
    p_flat = p2d_mean.ravel()
    k_iso_edges = np.linspace(0.0, np.pi * np.sqrt(2.0) + 1e-6, 65)
    k_iso_cen = 0.5 * (k_iso_edges[:-1] + k_iso_edges[1:])
    p_iso_1d = np.array([
        float(np.mean(p_flat[(kr_flat >= k_iso_edges[i]) & (kr_flat < k_iso_edges[i + 1])]))
        if np.any((kr_flat >= k_iso_edges[i]) & (kr_flat < k_iso_edges[i + 1])) else 1.0
        for i in range(len(k_iso_cen))
    ])
    p2d_iso = np.interp(kr, k_iso_cen, p_iso_1d)
    p2d_iso /= float(np.mean(p2d_iso))

    acf_mean = np.average(np.stack([r["acf_2d"] for r in results], axis=0), axis=0, weights=weights)
    p_rad_mean = np.average(np.stack([r["p_radial_ratio"] for r in results], axis=0), axis=0, weights=weights)
    p_rad_std = np.std(np.stack([r["p_radial_ratio"] for r in results], axis=0), axis=0)

    eff_mean = compute_effective_noise_variance_ratio(p2d_mean, psf_fwhm_arcsec=0.70)

    # Identify worst-case anisotropic tile (largest |e_noise_1_midk|)
    worst_idx = int(np.argmax([abs(r["e_noise_1_midk"]) for r in results]))
    p2d_worst = results[worst_idx]["p2d_ratio"].astype(np.float64)
    p2d_worst /= float(np.mean(p2d_worst))

    # Correlations of noise anisotropy & low-k boost with Dec, IQFINAL, N_exp, WCS shear
    decs = np.array([r["dec"] for r in results])
    iqs = np.array([r["iqfinal"] for r in results])
    nexps = np.array([r["n_exps"] for r in results], dtype=np.float64)
    wcs_g = np.array([r["wcs"]["g_tot_corner_max"] for r in results])
    e1_mid = np.array([r["e_noise_1_midk"] for r in results])
    e2_mid = np.array([r["e_noise_2_midk"] for r in results])
    e1_all = np.array([r["e_noise_1"] for r in results])
    p_lowk = np.array([r["p_lowk_ratio"] for r in results])
    rho10 = np.array([r["rho_10"] for r in results])
    rho01 = np.array([r["rho_01"] for r in results])

    def _corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_r": 0.0, "spearman_p": 1.0}
        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)
        return {
            "pearson_r": float(pr), "pearson_p": float(pp),
            "spearman_r": float(sr), "spearman_p": float(sp),
        }

    correlations = {
        "e_noise_1_midk_vs_dec": _corr(decs, e1_mid),
        "e_noise_1_midk_vs_iqfinal": _corr(iqs, e1_mid),
        "e_noise_1_midk_vs_n_exps": _corr(nexps, e1_mid),
        "e_noise_1_midk_vs_wcs_gmax": _corr(wcs_g, e1_mid),
        "e_noise_2_midk_vs_dec": _corr(decs, e2_mid),
        "p_lowk_ratio_vs_dec": _corr(decs, p_lowk),
        "p_lowk_ratio_vs_n_exps": _corr(nexps, p_lowk),
        "rho_diff_vs_dec": _corr(decs, rho10 - rho01),
    }

    # Stack harvested real empty sky stamps
    stamps_all = np.concatenate([r["stamps"] for r in results if len(r["stamps"]) > 0], axis=0)
    stamp_tile_idx = np.concatenate([
        np.full(len(r["stamps"]), r["tile_idx"], dtype=np.int32)
        for r in results if len(r["stamps"]) > 0
    ])
    stamp_wgt_sig = np.concatenate([
        r["stamp_wgt_sigma"] for r in results if len(r["stamps"]) > 0
    ])
    stamp_pix_sig = np.std(stamps_all.astype(np.float64), axis=(-2, -1)).astype(np.float32)

    npz_path = OUT_DIR / "burst16_real_empty_sky_stamps.npz"
    np.savez_compressed(
        npz_path,
        p2d_mean=p2d_mean.astype(np.float64),
        p2d_iso=p2d_iso.astype(np.float64),
        p2d_worst=p2d_worst.astype(np.float64),
        acf_mean=acf_mean.astype(np.float64),
        acf_lags=results[0]["acf_lags"],
        k_radial_bins=results[0]["k_radial_bins"],
        p_radial_mean=p_rad_mean,
        p_radial_std=p_rad_std,
        stamps=stamps_all,
        stamp_tile_idx=stamp_tile_idx,
        stamp_wgt_sigma=stamp_wgt_sig,
        stamp_pix_sigma=stamp_pix_sig,
    )

    # Strip large arrays from JSON summary
    per_tile_json = []
    for r in results:
        rc = {
            k: v for k, v in r.items()
            if k not in ("p2d_ratio", "p_radial_ratio", "k_radial_bins", "acf_2d", "acf_lags", "stamps", "stamp_wgt_sigma")
        }
        per_tile_json.append(rc)

    summary = {
        "n_tiles": len(results),
        "patch_size": int(PATCH_SIZE),
        "total_patches": int(np.sum(weights)),
        "total_stamps_63": int(len(stamps_all)),
        "elapsed_s": float(time.time() - t_start),
        "aggregate": {
            "p_lowk_ratio_mean": float(np.mean(p_lowk)),
            "p_lowk_ratio_std": float(np.std(p_lowk)),
            "p_highk_ratio_mean": float(np.mean([r["p_highk_ratio"] for r in results])),
            "rho_10_mean": float(np.mean(rho10)),
            "rho_10_std": float(np.std(rho10)),
            "rho_01_mean": float(np.mean(rho01)),
            "rho_01_std": float(np.std(rho01)),
            "rho_10_minus_01_mean": float(np.mean(rho10 - rho01)),
            "rho_10_minus_01_se": float(np.std(rho10 - rho01, ddof=1) / np.sqrt(len(results))),
            "rho_11_mean": float(np.mean([r["rho_11"] for r in results])),
            "rho_m11_mean": float(np.mean([r["rho_m11"] for r in results])),
            "rho_20_mean": float(np.mean([r["rho_20"] for r in results])),
            "rho_02_mean": float(np.mean([r["rho_02"] for r in results])),
            "e_noise_1_mean": float(np.mean(e1_all)),
            "e_noise_1_se": float(np.std(e1_all, ddof=1) / np.sqrt(len(results))),
            "e_noise_1_midk_mean": float(np.mean(e1_mid)),
            "e_noise_1_midk_se": float(np.std(e1_mid, ddof=1) / np.sqrt(len(results))),
            "e_noise_1_midk_max_abs": float(np.max(np.abs(e1_mid))),
            "e_noise_2_midk_mean": float(np.mean(e2_mid)),
            "e_noise_2_midk_se": float(np.std(e2_mid, ddof=1) / np.sqrt(len(results))),
            "worst_aniso_tile": results[worst_idx]["tile"],
            "worst_aniso_e_noise_1_midk": float(results[worst_idx]["e_noise_1_midk"]),
            "worst_aniso_dec": float(results[worst_idx]["dec"]),
            "wgt_vs_pix_var_ratio_mean": float(np.mean([r["wgt_vs_pix_var_ratio"] for r in results])),
            "wgt_vs_pix_var_ratio_std": float(np.std([r["wgt_vs_pix_var_ratio"] for r in results])),
            "skewness_mean": float(np.mean([r["skewness"] for r in results])),
            "excess_kurtosis_mean": float(np.mean([r["excess_kurtosis"] for r in results])),
            "wcs_g_tot_corner_max_mean": float(np.mean(wcs_g)),
            "wcs_g_tot_corner_max_max": float(np.max(wcs_g)),
            "eff_var_ratio_mean_p2d": {
                "gs_moment_b_ratio": float(eff_mean.gs_moment_b_ratio),
                "gs_moment_a1_ratio": float(eff_mean.gs_moment_a1_ratio),
                "gs_moment_a2_ratio": float(eff_mean.gs_moment_a2_ratio),
                "gs_flux_ratio": float(eff_mean.gs_flux_ratio),
                "gs_aniso_a1_vs_a2": float(eff_mean.gs_aniso_a1_vs_a2),
                "mcal_aperture_ratio": float(eff_mean.mcal_aperture_ratio),
                "mcal_reconv_ratio": float(eff_mean.mcal_reconv_ratio),
                "mcal_aniso_x_vs_y": float(eff_mean.mcal_aniso_x_vs_y),
            },
        },
        "correlations": correlations,
        "tiles": per_tile_json,
    }

    json_path = OUT_DIR / "burst16_sky_noise_census.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    log("=" * 72)
    log(f"SUMMARY across {len(results)} real UNIONS CFIS tiles ({summary['total_patches']} {PATCH_SIZE}x{PATCH_SIZE} patches, {summary['total_stamps_63']} 63x63 stamps):")
    agg = summary["aggregate"]
    log(f"  P_lowk / sigma_pix^2  = {agg['p_lowk_ratio_mean']:.4f} ± {agg['p_lowk_ratio_std']:.4f}  (P_highk = {agg['p_highk_ratio_mean']:.4f})")
    log(f"  Nearest-neighbor ACF  : rho(1,0)={agg['rho_10_mean']:+.4f}, rho(0,1)={agg['rho_01_mean']:+.4f}, rho(1,1)={agg['rho_11_mean']:+.4f}, rho(2,0)={agg['rho_20_mean']:+.4f}")
    log(f"  Anisotropy e_noise_1  : all-k={agg['e_noise_1_mean']:+.4f}±{agg['e_noise_1_se']:.4f}, mid-k={agg['e_noise_1_midk_mean']:+.4f}±{agg['e_noise_1_midk_se']:.4f}, worst={agg['worst_aniso_e_noise_1_midk']:+.4f} ({agg['worst_aniso_tile']})")
    log(f"  Effective var ratios  : gs_B={agg['eff_var_ratio_mean_p2d']['gs_moment_b_ratio']:.4f}, gs_A1={agg['eff_var_ratio_mean_p2d']['gs_moment_a1_ratio']:.4f}, gs_F={agg['eff_var_ratio_mean_p2d']['gs_flux_ratio']:.4f}, mcal_aper={agg['eff_var_ratio_mean_p2d']['mcal_aperture_ratio']:.4f}, mcal_rec={agg['eff_var_ratio_mean_p2d']['mcal_reconv_ratio']:.4f}")
    log(f"  Weight-map / pix var  : {agg['wgt_vs_pix_var_ratio_mean']:.4f} ± {agg['wgt_vs_pix_var_ratio_std']:.4f}")
    log(f"  1-pt non-Gaussianity  : skewness={agg['skewness_mean']:+.4f}, excess_kurtosis={agg['excess_kurtosis_mean']:+.4f}")
    log(f"  WCS corner |g_wcs|max : mean={agg['wcs_g_tot_corner_max_mean']:.2e}, max={agg['wcs_g_tot_corner_max_max']:.2e}")
    log(f"Saved -> {json_path} and {npz_path} in {summary['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
