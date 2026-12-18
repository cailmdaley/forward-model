#!/usr/bin/env python3
"""Curiosity Delta Burst 21 — Stage 1: Real UNIONS CFIS MegaCam Empty-Sky Galactic
Cirrus Gradient & Curvature Census, External Dust-Filament Alignment, and Real
High-Cirrus vs Low-Cirrus Empty-Sky Stamp Harvest.

Cross-matches all available UNIONS CFIS MegaCam `r`-band coadd tiles on Nibi
(`/project/def-mjhudson/unions-wl/tiles/CFIS.*.r.fits`) against:
  - Planck PR2 GNILC dust opacity `tau_353` (`E(B-V)_GNILC = 1.49e4 * tau_353`)
  - Chiang (2023) LSS-decontaminated CSFD `E(B-V)` (`csfd_ebv.fits`)
  - Original SFD98 `E(B-V)` (`sfd_ebv.fits`)

Selects 14 matched High-Cirrus (top decile `E(B-V)`) vs 14 Low-Cirrus (bottom decile)
real UNIONS tiles matched in seeing (`IQFINAL`) and `N_exp`. On each tile:
  1. Measures local dust gradient magnitude `|grad I_dust|` and filament orientation
     `phi_cirrus` in tangent-plane image coordinates `(x, y)` from Planck GNILC + CSFD.
  2. Extracts strictly object-masked empty-sky patches (ZERO real galaxies!) at
     multiple angular scales: `64x64` (`11.9"`), `128x128` (`23.8"`), and `256x256`
     (`47.6"`), measuring linear gradients `(gx, gy)`, isotropic Laplacian `nabla^2 B`,
     anisotropic spin-2 quadrupole `(q1, q2)`, filament-aligned `(q_parallel, q_cross)`,
     and low-k power excess `P_lowk / sigma_pix^2`.
  3. Harvests `63x63` pure empty-sky stamps (160 per tile = 2,240 high-cirrus + 2,240
     low-cirrus) tagged with each tile's `phi_cirrus`, `ebv_csfd`, `ebv_gnilc`,
     `sigma_pix`, and `sigma_wgt` for Stage 2 CRN mock shear injection.
  4. Computes the footprint-wide spin-2 spatial autocorrelation `xi_+/-^q(theta)` of the
     external cirrus quadrupole across the UNIONS footprint to propagate any measured
     additive shear bias into `Delta xi_+(theta)` and `Delta xi_B(theta)`.

HARD BLINDING WALL: Strictly empty sky patches, external Galactic dust maps, and
coadd headers ONLY. ZERO real UNIONS galaxy shear (`e1`, `e2`) is ever loaded.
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

import healpy as hp
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from scipy import ndimage, stats

from narcissus.images.psf.cirrus_forensics import (
    compute_dust_tangent_gradient_and_orientation,
    measure_patch_cirrus_metrics,
    summarize_tile_cirrus_patches,
)
from narcissus.images.psf.coadd_boundary_forensics import MEGAMCAM_PIXEL_SCALE_ARCSEC
from narcissus.images.psf.coadd_correlated_noise_forensics import extract_empty_sky_patches

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
DUST_DIR = Path("/project/6001537/cmurray/dust_in_our_universe_data/mw_dust")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
FUNPACK = "/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v4/Compiler/gcccore/cfitsio/4.5.0/bin/funpack"

N_TILES_PER_REGIME = 14
N_PATCHES_64 = 160
N_PATCHES_128 = 80
N_PATCHES_256 = 32
STAMP_SIZE = 63
N_STAMPS_PER_TILE = 160
PX_SCALE = MEGAMCAM_PIXEL_SCALE_ARCSEC


def log(msg: str) -> None:
    print(f"[Burst 21 Stage 1] {msg}", flush=True)


def _icrs_to_gal_lonlat(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert ICRS (RA, Dec) in degrees to Galactic (l, b) in degrees."""
    sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    g = sc.galactic
    return np.asarray(g.l.deg, dtype=np.float64), np.asarray(g.b.deg, dtype=np.float64)


def _sample_dust_tangent_grid(
    dust_map: np.ndarray,
    nside: int,
    ra_deg: float,
    dec_deg: float,
    is_galactic: bool,
    grid_n: int = 15,
    step_arcmin: float = 2.0,
) -> np.ndarray:
    """Sample a 2D tangent-plane grid around (ra_deg, dec_deg) in image (x, y) coords.

    Standard CFIS TAN coadds have +x = West (-RA * cos(Dec)) and +y = North (+Dec).
    """
    offs = (np.arange(grid_n, dtype=np.float64) - 0.5 * (grid_n - 1)) * (step_arcmin / 60.0)
    dx, dy = np.meshgrid(offs, offs)
    cos_d = max(float(np.cos(np.deg2rad(dec_deg))), 0.05)
    ra_g = (ra_deg - dx / cos_d) % 360.0
    dec_g = np.clip(dec_deg + dy, -89.99, 89.99)
    if is_galactic:
        gl, gb = _icrs_to_gal_lonlat(ra_g.ravel(), dec_g.ravel())
        vals = hp.get_interp_val(dust_map, gl, gb, lonlat=True)
    else:
        vals = hp.get_interp_val(dust_map, ra_g.ravel(), dec_g.ravel(), lonlat=True)
    return vals.reshape((grid_n, grid_n))


def _load_dust_maps() -> dict[str, Any]:
    """Load Planck GNILC tau_353, CSFD E(B-V), and SFD98 E(B-V)."""
    gnilc_tau = hp.read_map(str(DUST_DIR / "COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits"), verbose=False)
    ebv_gnilc = np.asarray(gnilc_tau, dtype=np.float64) * 1.49e4
    csfd = np.asarray(hp.read_map(str(DUST_DIR / "csfd_ebv.fits"), verbose=False), dtype=np.float64)
    sfd = np.asarray(hp.read_map(str(DUST_DIR / "sfd_ebv.fits"), verbose=False), dtype=np.float64)
    return {
        "gnilc": ebv_gnilc,
        "gnilc_nside": hp.npix2nside(ebv_gnilc.size),
        "csfd": csfd,
        "csfd_nside": hp.npix2nside(csfd.size),
        "sfd": sfd,
        "sfd_nside": hp.npix2nside(sfd.size),
    }


def scan_and_match_tiles(dust: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cross-match all CFIS tiles with external dust maps and select matched high/low cirrus."""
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
            if not (np.isfinite(iq) and 0.45 <= iq <= 0.95 and np.isfinite(ra) and np.isfinite(dec)):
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
            })
        except Exception:
            continue

    ras = np.array([c["ra"] for c in cands], dtype=np.float64)
    decs = np.array([c["dec"] for c in cands], dtype=np.float64)
    gl, gb = _icrs_to_gal_lonlat(ras, decs)

    # All three maps (GNILC, CSFD, SFD) are in Galactic RING coordinates
    ebv_gnilc_vals = hp.get_interp_val(dust["gnilc"], gl, gb, lonlat=True)
    ebv_csfd_vals = hp.get_interp_val(dust["csfd"], gl, gb, lonlat=True)
    ebv_sfd_vals = hp.get_interp_val(dust["sfd"], gl, gb, lonlat=True)

    for i, c in enumerate(cands):
        c["gal_l"] = float(gl[i])
        c["gal_b"] = float(gb[i])
        c["ebv_gnilc"] = float(ebv_gnilc_vals[i])
        c["ebv_csfd"] = float(ebv_csfd_vals[i])
        c["ebv_sfd"] = float(ebv_sfd_vals[i])

    # Top decile (high cirrus) vs bottom decile (low cirrus) by CSFD E(B-V)
    csfd_arr = np.array([c["ebv_csfd"] for c in cands])
    q10 = float(np.quantile(csfd_arr, 0.10))
    q50 = float(np.quantile(csfd_arr, 0.50))
    q90 = float(np.quantile(csfd_arr, 0.90))
    q95 = float(np.quantile(csfd_arr, 0.95))

    hi_pool = [c for c in cands if c["ebv_csfd"] >= q90]
    lo_pool = [c for c in cands if c["ebv_csfd"] <= q10]

    # Sort high-cirrus pool by highest E(B-V), then pick N_TILES_PER_REGIME spanning IQFINAL
    hi_pool.sort(key=lambda d: (-d["ebv_csfd"], d["tile"]))
    hi_sel = hi_pool[: max(N_TILES_PER_REGIME * 2, len(hi_pool))]
    # Pick N_TILES_PER_REGIME highest-cirrus tiles that have a good IQ/N_exp match in lo_pool
    used_lo: set[str] = set()
    selected: list[dict[str, Any]] = []
    hi_chosen: list[dict[str, Any]] = []
    lo_chosen: list[dict[str, Any]] = []

    for htile in hi_sel:
        if len(hi_chosen) >= N_TILES_PER_REGIME:
            break
        best_lo = None
        best_cost = 1e9
        for ltile in lo_pool:
            if ltile["tile"] in used_lo:
                continue
            cost = abs(ltile["iqfinal"] - htile["iqfinal"]) / 0.05 + abs(ltile["n_exps"] - htile["n_exps"]) / 2.0
            if cost < best_cost:
                best_cost = cost
                best_lo = ltile
        if best_lo is not None:
            used_lo.add(best_lo["tile"])
            ht = dict(htile, regime="high_cirrus", pair_id=len(hi_chosen))
            lt = dict(best_lo, regime="low_cirrus", pair_id=len(hi_chosen))
            hi_chosen.append(ht)
            lo_chosen.append(lt)

    selected = hi_chosen + lo_chosen

    # Compute local dust tangent-plane gradient & filament orientation for each selected tile
    for c in selected:
        g_grid = _sample_dust_tangent_grid(
            dust["gnilc"], dust["gnilc_nside"], c["ra"], c["dec"], is_galactic=True, grid_n=15, step_arcmin=2.0
        )
        c_grid = _sample_dust_tangent_grid(
            dust["csfd"], dust["csfd_nside"], c["ra"], c["dec"], is_galactic=True, grid_n=15, step_arcmin=2.0
        )
        g_info = compute_dust_tangent_gradient_and_orientation(g_grid, grid_step_arcmin=2.0)
        c_info = compute_dust_tangent_gradient_and_orientation(c_grid, grid_step_arcmin=2.0)
        c["dust_gnilc"] = g_info
        c["dust_csfd"] = c_info
        # Primary cirrus filament orientation from Planck GNILC (high SNR on 5' scales)
        c["phi_cirrus_rad"] = float(g_info["phi_ridge_from_grad_rad"])
        c["phi_cirrus_hess_rad"] = float(g_info["phi_ridge_from_hess_rad"])
        c["dust_grad_mag_per_arcmin"] = float(g_info["grad_mag_per_arcmin"])

    census_meta = {
        "n_total_tiles_scanned": len(cands),
        "csfd_ebv_q10": q10,
        "csfd_ebv_q50": q50,
        "csfd_ebv_q90": q90,
        "csfd_ebv_q95": q95,
        "n_high_cirrus": len(hi_chosen),
        "n_low_cirrus": len(lo_chosen),
        "high_cirrus_iq_med": float(np.median([t["iqfinal"] for t in hi_chosen])),
        "low_cirrus_iq_med": float(np.median([t["iqfinal"] for t in lo_chosen])),
        "high_cirrus_nexp_med": float(np.median([t["n_exps"] for t in hi_chosen])),
        "low_cirrus_nexp_med": float(np.median([t["n_exps"] for t in lo_chosen])),
        "high_cirrus_ebv_csfd_med": float(np.median([t["ebv_csfd"] for t in hi_chosen])),
        "low_cirrus_ebv_csfd_med": float(np.median([t["ebv_csfd"] for t in lo_chosen])),
        "high_cirrus_ebv_gnilc_med": float(np.median([t["ebv_gnilc"] for t in hi_chosen])),
        "low_cirrus_ebv_gnilc_med": float(np.median([t["ebv_gnilc"] for t in lo_chosen])),
    }
    return selected, census_meta


def _extract_source_masked_large_patches(
    image: np.ndarray,
    weight: np.ndarray,
    patch_size: int,
    n_patches: int,
    seed: int,
) -> list[np.ndarray]:
    """Extract source-masked (NaN) uniform-weight patches at 128px/256px scales."""
    ny, nx = image.shape
    valid = np.isfinite(image) & np.isfinite(weight) & (weight > 0.0)
    w_med = float(np.median(weight[valid]))
    med_img = float(np.median(image[valid]))
    mad = float(np.median(np.abs(image[valid] - med_img)))
    sig_tile = max(1.4826 * mad, 1e-6)

    # Conservative source detection + dilation
    smooth = ndimage.gaussian_filter(np.where(valid, image - med_img, 0.0), sigma=1.5)
    smooth_sig = max(1.4826 * float(np.median(np.abs(smooth[valid]))), 1e-6)
    src = (smooth > 3.5 * smooth_sig) | (np.abs(image - med_img) > 5.0 * sig_tile) | (~valid)
    y_k, x_k = np.ogrid[-7:8, -7:8]
    struct = (x_k * x_k + y_k * y_k) <= 49
    mask = ndimage.binary_dilation(src, structure=struct)

    margin = 128
    xs = np.arange(margin, nx - margin - patch_size, patch_size)
    ys = np.arange(margin, ny - margin - patch_size, patch_size)
    coords = [(int(y0), int(x0)) for y0 in ys for x0 in xs]
    rng = np.random.default_rng(seed)
    rng.shuffle(coords)

    out: list[np.ndarray] = []
    for y0, x0 in coords:
        if len(out) >= n_patches:
            break
        m_sub = mask[y0 : y0 + patch_size, x0 : x0 + patch_size]
        sky_frac = 1.0 - float(np.mean(m_sub))
        if sky_frac < 0.65:
            continue
        w_sub = weight[y0 : y0 + patch_size, x0 : x0 + patch_size]
        w_sky = w_sub[~m_sub]
        if w_sky.size < 100:
            continue
        wm = float(np.median(w_sky))
        if wm < 0.2 * w_med:
            continue
        if (float(np.percentile(w_sky, 95)) - float(np.percentile(w_sky, 5))) / wm > 0.10:
            continue
        p = image[y0 : y0 + patch_size, x0 : x0 + patch_size].astype(np.float64).copy()
        p[m_sub] = np.nan
        out.append(p)
    return out


def process_one_tile(args: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    """Worker: measure multi-scale empty-sky cirrus gradients/curvature and harvest stamps."""
    idx, meta = args
    t0 = time.time()
    tile = meta["tile"]
    tmp_dir = Path(os.environ.get("SLURM_TMPDIR", "/tmp")) / f"b21_tile_{os.getpid()}_{idx}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wgt_unpacked = tmp_dir / f"{tile}.r.weight.fits"

    try:
        subprocess.run([FUNPACK, "-O", str(wgt_unpacked), meta["wgt_path"]], check=True, capture_output=True)
        with fits.open(meta["img_path"], memmap=False) as h_img:
            img_data = next(h.data for h in h_img if h.data is not None and h.data.ndim == 2)
            img = np.asarray(img_data, dtype=np.float32)
        with fits.open(wgt_unpacked, memmap=False) as h_wgt:
            wgt_data = next(h.data for h in h_wgt if h.data is not None and h.data.ndim == 2)
            wgt = np.asarray(wgt_data, dtype=np.float32)
    finally:
        if wgt_unpacked.exists():
            wgt_unpacked.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    # 1. Pure object-free 64x64 patches (11.9")
    patches_64, pinfo_64 = extract_empty_sky_patches(
        img, wgt, patch_size=64, n_patches=N_PATCHES_64, seed=20261221 + idx * 101
    )
    phi_c = float(meta["phi_cirrus_rad"])
    m64 = [measure_patch_cirrus_metrics(p, pixel_scale_arcsec=PX_SCALE) for p in patches_64]
    s64 = summarize_tile_cirrus_patches(m64, phi_cirrus_rad=phi_c)

    # 2. Source-masked 128x128 (23.8") and 256x256 (47.6") patches
    patches_128 = _extract_source_masked_large_patches(img, wgt, 128, N_PATCHES_128, seed=20262221 + idx * 101)
    m128 = [measure_patch_cirrus_metrics(p, pixel_scale_arcsec=PX_SCALE) for p in patches_128]
    s128 = summarize_tile_cirrus_patches(m128, phi_cirrus_rad=phi_c) if len(m128) >= 4 else None

    patches_256 = _extract_source_masked_large_patches(img, wgt, 256, N_PATCHES_256, seed=20263221 + idx * 101)
    m256 = [measure_patch_cirrus_metrics(p, pixel_scale_arcsec=PX_SCALE) for p in patches_256]
    s256 = summarize_tile_cirrus_patches(m256, phi_cirrus_rad=phi_c) if len(m256) >= 4 else None

    # 3. Harvest 63x63 empty-sky stamps for Stage 2 CRN injection
    stamps_63, sinfo_63 = extract_empty_sky_patches(
        img, wgt, patch_size=STAMP_SIZE, n_patches=N_STAMPS_PER_TILE, seed=20264221 + idx * 101
    )
    sigma_wgt_med = float(1.0 / np.sqrt(max(float(pinfo_64.get("w_tile_med", 1.0)), 1e-12)))

    def _to_dict(s: Any) -> dict[str, Any] | None:
        if s is None:
            return None
        return {
            "n_patches": s.n_patches,
            "sigma_pix_med": s.sigma_pix_med,
            "grad_rms_per_arcsec": s.grad_rms_per_arcsec,
            "grad_rms_norm": s.grad_rms_norm,
            "q_rms_per_arcsec2": s.q_rms_per_arcsec2,
            "q_rms_norm": s.q_rms_norm,
            "laplacian_rms_per_arcsec2": s.laplacian_rms_per_arcsec2,
            "laplacian_rms_norm": s.laplacian_rms_norm,
            "lowk_power_ratio_med": s.lowk_power_ratio_med,
            "q_parallel_mean": s.q_parallel_mean,
            "q_parallel_err": s.q_parallel_err,
            "q_cross_mean": s.q_cross_mean,
            "q_cross_err": s.q_cross_err,
            "grad_parallel_mean": s.grad_parallel_mean,
            "grad_parallel_err": s.grad_parallel_err,
            "grad_perp_mean": s.grad_perp_mean,
            "grad_perp_err": s.grad_perp_err,
        }

    elapsed = time.time() - t0
    rec = {
        "tile_idx": idx,
        "tile": tile,
        "regime": meta["regime"],
        "pair_id": meta["pair_id"],
        "ra": meta["ra"],
        "dec": meta["dec"],
        "gal_l": meta["gal_l"],
        "gal_b": meta["gal_b"],
        "iqfinal": meta["iqfinal"],
        "n_exps": meta["n_exps"],
        "ebv_csfd": meta["ebv_csfd"],
        "ebv_gnilc": meta["ebv_gnilc"],
        "ebv_sfd": meta["ebv_sfd"],
        "phi_cirrus_rad": phi_c,
        "phi_cirrus_hess_rad": float(meta["phi_cirrus_hess_rad"]),
        "dust_grad_mag_per_arcmin": float(meta["dust_grad_mag_per_arcmin"]),
        "sigma_wgt_med": sigma_wgt_med,
        "scale_64": _to_dict(s64),
        "scale_128": _to_dict(s128),
        "scale_256": _to_dict(s256),
        "n_stamps_63": int(stamps_63.shape[0]),
        "elapsed_s": elapsed,
    }
    return {
        "record": rec,
        "stamps_63": stamps_63.astype(np.float32),
    }


def compute_footprint_dust_quadrupole_xi(dust: dict[str, Any]) -> dict[str, Any]:
    """Compute spin-2 autocorrelation xi_+/-^q(theta) of the UNIONS footprint dust quadrupole."""
    import treecorr
    import h5py

    # Use UNIONS v2 clean footprint at NSIDE=1024 (subsampled to NSIDE=256 for fast 2.5'-250' xi_+/-)
    sp_h5 = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5")
    with h5py.File(sp_h5, "r") as hf:
        pix_1024 = hf["pix"][:]
    # Downgrade to NSIDE=256 (~13.7' pixels, plus NSIDE=512 ~6.9' for smaller scales)
    ra_p, dec_p = hp.pix2ang(1024, pix_1024, lonlat=True)
    pix_512 = np.unique(hp.ang2pix(512, ra_p, dec_p, lonlat=True))
    ra_512, dec_512 = hp.pix2ang(512, pix_512, lonlat=True)

    # Compute spin-2 Hessian quadrupole of Planck GNILC E(B-V) on a smooth 10' scale via alm derivatives
    gnilc_512 = hp.ud_grade(dust["gnilc"], nside_out=512)
    # Smooth with 10 arcmin FWHM to get clean filamentary quadrupole without pixel noise
    gnilc_sm = hp.smoothing(gnilc_512, fwhm=np.deg2rad(10.0 / 60.0), verbose=False)
    alm = hp.map2alm(gnilc_sm, lmax=3 * 512 - 1)
    # First derivatives on the sphere in Galactic coords
    _, dth, dph = hp.alm2map_der1(alm, 512)
    # Construct local spin-2 filament alignment tensor from gradient outer product:
    # g1_d = dth^2 - dph^2, g2_d = 2 * dth * dph (spin-2 field aligned with dust filaments!)
    gl, gb = _icrs_to_gal_lonlat(ra_512, dec_512)
    g_pix = hp.ang2pix(512, gl, gb, lonlat=True)
    dt = dth[g_pix]
    dp = dph[g_pix]
    # Normalize by RMS so var(q) = 1
    q1_raw = dt * dt - dp * dp
    q2_raw = 2.0 * dt * dp
    q_rms = float(np.sqrt(np.mean(q1_raw**2 + q2_raw**2)))
    q1_norm = q1_raw / max(q_rms, 1e-18)
    q2_norm = q2_raw / max(q_rms, 1e-18)

    # Exact 20 UNIONS 3x2pt theta bins (2.5' to 250')
    gg = treecorr.GGCorrelation(
        min_sep=2.5, max_sep=250.0, nbins=20, sep_units="arcmin", bin_slop=0.1, num_threads=8
    )
    cat = treecorr.Catalog(ra=ra_512, dec=dec_512, g1=q1_norm, g2=q2_norm, ra_units="deg", dec_units="deg")
    gg.process(cat)
    return {
        "n_pix_512": int(pix_512.size),
        "theta_arcmin": gg.meanr.tolist(),
        "xi_plus_q_norm": gg.xip.tolist(),
        "xi_minus_q_norm": gg.xim.tolist(),
        "var_q_norm": float(np.mean(q1_norm**2 + q2_norm**2)),
        "raw_grad_sq_rms": q_rms,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("Loading external Galactic dust maps (Planck GNILC, CSFD, SFD98)...")
    dust = _load_dust_maps()

    log("Scanning all real UNIONS CFIS r-band coadd tiles and matching high vs low cirrus...")
    selected, census_meta = scan_and_match_tiles(dust)
    log(
        f"Scanned {census_meta['n_total_tiles_scanned']} tiles: CSFD E(B-V) q10={census_meta['csfd_ebv_q10']:.4f}, "
        f"q50={census_meta['csfd_ebv_q50']:.4f}, q90={census_meta['csfd_ebv_q90']:.4f}, q95={census_meta['csfd_ebv_q95']:.4f}."
    )
    log(
        f"Selected {census_meta['n_high_cirrus']} high-cirrus (med E(B-V)={census_meta['high_cirrus_ebv_csfd_med']:.4f}, "
        f"IQ={census_meta['high_cirrus_iq_med']:.3f}\", N_exp={census_meta['high_cirrus_nexp_med']:.0f}) vs "
        f"{census_meta['n_low_cirrus']} low-cirrus (med E(B-V)={census_meta['low_cirrus_ebv_csfd_med']:.4f}, "
        f"IQ={census_meta['low_cirrus_iq_med']:.3f}\", N_exp={census_meta['low_cirrus_nexp_med']:.0f})."
    )

    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), len(selected))
    log(f"Processing {len(selected)} tiles in parallel with {n_workers} workers...")
    tile_records: list[dict[str, Any]] = []
    all_stamps: list[np.ndarray] = []
    stamp_tile_idx: list[np.ndarray] = []
    stamp_regime: list[np.ndarray] = []
    stamp_phi: list[np.ndarray] = []
    stamp_sigma_pix: list[np.ndarray] = []
    stamp_sigma_wgt: list[np.ndarray] = []
    stamp_ebv_csfd: list[np.ndarray] = []

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(process_one_tile, list(enumerate(selected))):
            rec = res["record"]
            st = res["stamps_63"]
            tile_records.append(rec)
            s64 = rec["scale_64"]
            log(
                f"  [{rec['regime']:11s}] {rec['tile']} (E(B-V)={rec['ebv_csfd']:.4f}, IQ={rec['iqfinal']:.3f}\", "
                f"N_exp={rec['n_exps']}): grad_norm64={s64['grad_rms_norm']:.5f}, "
                f"q_norm64={s64['q_rms_norm']:.5f}, lowk64={s64['lowk_power_ratio_med']:.3f}, "
                f"q_par64={s64['q_parallel_mean']:+.5f}±{s64['q_parallel_err']:.5f} ({rec['elapsed_s']:.1f}s)"
            )
            n_st = st.shape[0]
            all_stamps.append(st)
            stamp_tile_idx.append(np.full(n_st, rec["tile_idx"], dtype=np.int32))
            stamp_regime.append(np.full(n_st, 1 if rec["regime"] == "high_cirrus" else 0, dtype=np.int8))
            stamp_phi.append(np.full(n_st, rec["phi_cirrus_rad"], dtype=np.float32))
            stamp_sigma_pix.append(np.full(n_st, s64["sigma_pix_med"], dtype=np.float32))
            stamp_sigma_wgt.append(np.full(n_st, rec["sigma_wgt_med"], dtype=np.float32))
            stamp_ebv_csfd.append(np.full(n_st, rec["ebv_csfd"], dtype=np.float32))

    # Aggregate high-cirrus vs low-cirrus statistics across all 3 scales
    def _agg_regime(regime: str, scale_key: str) -> dict[str, Any]:
        sub = [r for r in tile_records if r["regime"] == regime and r[scale_key] is not None]
        if not sub:
            return {}
        g_norm = np.array([r[scale_key]["grad_rms_norm"] for r in sub])
        q_norm = np.array([r[scale_key]["q_rms_norm"] for r in sub])
        lap_norm = np.array([r[scale_key]["laplacian_rms_norm"] for r in sub])
        lowk = np.array([r[scale_key]["lowk_power_ratio_med"] for r in sub])
        q_par = np.array([r[scale_key]["q_parallel_mean"] for r in sub])
        q_crs = np.array([r[scale_key]["q_cross_mean"] for r in sub])
        g_par = np.array([r[scale_key]["grad_parallel_mean"] for r in sub])
        g_perp = np.array([r[scale_key]["grad_perp_mean"] for r in sub])
        n = len(sub)
        return {
            "n_tiles": n,
            "grad_rms_norm_mean": float(np.mean(g_norm)),
            "grad_rms_norm_sem": float(np.std(g_norm, ddof=1) / np.sqrt(n)),
            "q_rms_norm_mean": float(np.mean(q_norm)),
            "q_rms_norm_sem": float(np.std(q_norm, ddof=1) / np.sqrt(n)),
            "laplacian_rms_norm_mean": float(np.mean(lap_norm)),
            "laplacian_rms_norm_sem": float(np.std(lap_norm, ddof=1) / np.sqrt(n)),
            "lowk_power_ratio_mean": float(np.mean(lowk)),
            "lowk_power_ratio_sem": float(np.std(lowk, ddof=1) / np.sqrt(n)),
            "q_parallel_mean": float(np.mean(q_par)),
            "q_parallel_sem": float(np.std(q_par, ddof=1) / np.sqrt(n)),
            "q_cross_mean": float(np.mean(q_crs)),
            "q_cross_sem": float(np.std(q_crs, ddof=1) / np.sqrt(n)),
            "grad_parallel_mean": float(np.mean(g_par)),
            "grad_parallel_sem": float(np.std(g_par, ddof=1) / np.sqrt(n)),
            "grad_perp_mean": float(np.mean(g_perp)),
            "grad_perp_sem": float(np.std(g_perp, ddof=1) / np.sqrt(n)),
        }

    summary_by_scale: dict[str, Any] = {}
    for sk in ("scale_64", "scale_128", "scale_256"):
        hi_agg = _agg_regime("high_cirrus", sk)
        lo_agg = _agg_regime("low_cirrus", sk)
        # Paired t-test & Spearman vs E(B-V) across all 28 tiles
        ebv_all = np.array([r["ebv_csfd"] for r in tile_records if r[sk] is not None])
        g_all = np.array([r[sk]["grad_rms_norm"] for r in tile_records if r[sk] is not None])
        q_all = np.array([r[sk]["q_rms_norm"] for r in tile_records if r[sk] is not None])
        lk_all = np.array([r[sk]["lowk_power_ratio_med"] for r in tile_records if r[sk] is not None])
        r_g, p_g = stats.spearmanr(ebv_all, g_all)
        r_q, p_q = stats.spearmanr(ebv_all, q_all)
        r_lk, p_lk = stats.spearmanr(ebv_all, lk_all)
        summary_by_scale[sk] = {
            "high_cirrus": hi_agg,
            "low_cirrus": lo_agg,
            "ratio_hi_over_lo_grad": float(hi_agg["grad_rms_norm_mean"] / max(lo_agg["grad_rms_norm_mean"], 1e-12)),
            "ratio_hi_over_lo_q": float(hi_agg["q_rms_norm_mean"] / max(lo_agg["q_rms_norm_mean"], 1e-12)),
            "delta_lowk_hi_minus_lo": float(hi_agg["lowk_power_ratio_mean"] - lo_agg["lowk_power_ratio_mean"]),
            "spearman_ebv_vs_grad": {"rho": float(r_g), "p": float(p_g)},
            "spearman_ebv_vs_q": {"rho": float(r_q), "p": float(p_q)},
            "spearman_ebv_vs_lowk": {"rho": float(r_lk), "p": float(p_lk)},
        }

    log("Computing UNIONS footprint dust-quadrupole spin-2 autocorrelation xi_+/-^q(theta)...")
    dust_xi = compute_footprint_dust_quadrupole_xi(dust)

    out_json = OUT_DIR / "burst21_cirrus_sky_census.json"
    out_npz = OUT_DIR / "burst21_cirrus_empty_sky_stamps.npz"
    payload = {
        "census_meta": census_meta,
        "summary_by_scale": summary_by_scale,
        "dust_quadrupole_xi": dust_xi,
        "tiles": tile_records,
        "elapsed_s": time.time() - t0,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    np.savez_compressed(
        out_npz,
        stamps_63=np.concatenate(all_stamps, axis=0),
        tile_idx=np.concatenate(stamp_tile_idx),
        regime=np.concatenate(stamp_regime),
        phi_cirrus_rad=np.concatenate(stamp_phi),
        sigma_pix=np.concatenate(stamp_sigma_pix),
        sigma_wgt=np.concatenate(stamp_sigma_wgt),
        ebv_csfd=np.concatenate(stamp_ebv_csfd),
    )
    log(f"Saved {out_json} and {out_npz} ({np.concatenate(all_stamps, axis=0).shape[0]} stamps) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
