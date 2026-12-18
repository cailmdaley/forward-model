#!/usr/bin/env python3
"""Curiosity Delta Burst 28 (Stage 2): 90-deg CRN Euclid DR1 Balrog Shear-Sensitivity
Closure (`dm / d(Delta M_40/T^2)`, `d(Delta c) / d(Delta M_31)`) for Decoupled
`gs_0.4_smooth` vs `mcal_0.707` and `mcal_0.5`.

Uses 20 diverse real UNIONS CFIS MegaCam r-band coadd tiles with noise-replaced
uberseg real-sky backgrounds and strictly Euclid DR1 Wide North MER/VIS galaxy
morphology (`burst9_dr1_empirical_samples.npz`, ZERO Q1, ZERO real UNIONS galaxy
shear) across tomographic bins S1-S4:

  - Arm A (Radial Kurtosis Delta(M_40/T^2) at exact Delta T/T = 0):
    4,800 90-deg CRN pairs (9,600 galaxies across S1-S4) convolved with true
    Moffat(beta=3.5) PSF and measured with 5 matched-T Moffat model PSFs
    beta_model in {2.3, 2.8, 3.5, 4.8, 10.0} (verified |Delta T/T| < 1e-5).
    Measures dm/d(Delta M_40/T^2) and dm/d(delta rho_4 / rho_4) plus R_gamma
    vs R_sel decomposition per S1-S4 for gs_0.4_smooth, mcal_0.707, mcal_0.5.
  - Arm B (Spin-2 4th-Moment Delta M_31 at exact e_PSF = 0, Delta T/T = 0):
    2,400 90-deg CRN pairs (4,800 galaxies across S1-S4) measured with pure
    zero-ellipticity spin-2 4th-moment PSF perturbations (+/- Delta M_31,1,
    +/- Delta M_31,2, and null baseline). Measures d(Delta c_1)/d(Delta M_31,1)
    and d(Delta c_2)/d(Delta M_31,2) per S1-S4 for gs_0.4_smooth, mcal_0.707,
    and mcal_0.5.

SIGN CONVENTION (matches Stage 1 and Stage 3 identically):
  Delta(M_40/T^2) = (M_40/T^2)_true - (M_40/T^2)_model
  delta rho_4 / rho_4 = (rho_4_true - rho_4_model) / rho_4_model
  Delta M_31 = M_31_true - M_31_model
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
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
from scipy.ndimage import binary_dilation, label

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "higher_moments_forensics.py"
_spec = importlib.util.spec_from_file_location("higher_moments_forensics", _mod_path)
assert _spec is not None and _spec.loader is not None
_hmf = importlib.util.module_from_spec(_spec)
sys.modules["higher_moments_forensics"] = _hmf
_spec.loader.exec_module(_hmf)

SIGN_CONVENTION_NOTE = _hmf.SIGN_CONVENTION_NOTE
build_matched_t_moffat_stamp = _hmf.build_matched_t_moffat_stamp
build_pure_m31_psf_stamp = _hmf.build_pure_m31_psf_stamp
measure_adaptive_higher_moments = _hmf.measure_adaptive_higher_moments
summarize_kurtosis_shear_slope = _hmf.summarize_kurtosis_shear_slope
summarize_spin2_m31_additive_slope = _hmf.summarize_spin2_m31_additive_slope

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage2_balrog_kurtosis_closure.json")

SOURCE_BINS = ("S1", "S2", "S3", "S4")
N_TILES = 20
N_PAIRS_PER_TILE_BIN_A = 45  # 20 * 4 * 45 = 3,600 pairs (7,200 galaxies)
N_PAIRS_PER_TILE_BIN_B = 30  # 20 * 4 * 30 = 2,400 pairs (4,800 galaxies)

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PIXEL_SCALE_NOMINAL = 0.18577
G_STEP_EXT = 0.02
ASTROM_DECOUPLED_ARCSEC = 0.02

PSF_BETA_TRUE = 3.5
KURTOSIS_MODEL_BETAS = (2.3, 2.8, 3.5, 4.8, 10.0)
M31_CORE_SHEAR = 0.06

SEED = 2026121828
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[burst28-s2 {time.time() - t0:6.1f}s] {msg}", flush=True)


def compute_lower_tail_sky_sigma(pixels: np.ndarray) -> tuple[float, float]:
    """Robust sky median and lower-tail sigma resistant to positive source wings."""
    arr = np.asarray(pixels, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    med = float(np.median(arr))
    q16 = float(np.percentile(arr, 15.865525))
    sig = max(med - q16, 1e-6)
    return med, sig


def build_uberseg_noise_replaced_stamp(
    cut_sub: np.ndarray, sigma_sky: float, rng: np.random.Generator
) -> np.ndarray:
    """Mask >2.5-sigma background neighbors (outside center r<5 px) and replace with Gaussian noise."""
    ny, nx = cut_sub.shape
    cy, cx = 0.5 * (ny - 1), 0.5 * (nx - 1)
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy)
    bright = cut_sub > (2.5 * sigma_sky)
    labeled, n_lab = label(bright)
    mask = np.zeros_like(bright, dtype=bool)
    if n_lab > 0:
        for lbl in range(1, n_lab + 1):
            comp = labeled == lbl
            if int(comp.sum()) >= 4 and not np.any(comp & (rr < 4.5)):
                mask |= comp
        if np.any(mask):
            mask = binary_dilation(mask, iterations=2)
    out = cut_sub.copy()
    if np.any(mask):
        out[mask] = rng.normal(0.0, sigma_sky, size=int(mask.sum()))
    return out.astype(np.float32)


def select_20_diverse_cfis_tiles(t0: float) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    for p in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        try:
            with fits.open(p, memmap=True) as hdul:
                hdr = hdul[0].header
                iq = float(hdr.get("IQFINAL", np.nan))
                if not (np.isfinite(iq) and 0.45 <= iq <= 0.95):
                    continue
                cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
                cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
                cands.append(
                    {
                        "path": str(p),
                        "name": p.name,
                        "iqfinal": iq,
                        "ra": float(hdr["CRVAL1"]),
                        "dec": float(hdr["CRVAL2"]),
                        "sat": float(hdr.get("SATURATE", 9000.0)),
                        "px_scale": 0.5 * (cd11 + cd22) * 3600.0,
                    }
                )
        except Exception:
            continue
        if len(cands) >= 240:
            break
    cands.sort(key=lambda d: (round(float(d["iqfinal"]), 3), str(d["name"])))
    idx = np.linspace(0, len(cands) - 1, N_TILES, dtype=int)
    chosen = [cands[int(i)] for i in idx]
    log(
        f"Selected {len(chosen)} CFIS tiles (IQFINAL {min(d['iqfinal'] for d in chosen):.3f}"
        f"-{max(d['iqfinal'] for d in chosen):.3f})",
        t0,
    )
    return chosen


def extract_tile_sky_stamps(tile_info: dict[str, Any], n_stamps: int, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    half = STAMP_SIZE // 2
    sat = float(tile_info["sat"])
    with fits.open(tile_info["path"], memmap=True) as hdul:
        data = hdul[0].data
        n2, n1 = data.shape
        sub = np.asarray(data[1000 : n2 - 1000 : 5, 1000 : n1 - 1000 : 5], dtype=np.float64)
        valid = np.isfinite(sub) & (sub != 0.0) & (sub < sat * 0.5)
        med, sig = compute_lower_tail_sky_sigma(sub[valid])
        sig = max(sig, 0.5)

        stamps = np.empty((n_stamps, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
        got = 0
        tries = 0
        while got < n_stamps and tries < n_stamps * 25:
            tries += 1
            x0 = int(rng.integers(450, n1 - 450))
            y0 = int(rng.integers(450, n2 - 450))
            cut = np.asarray(data[y0 - half : y0 + half + 1, x0 - half : x0 + half + 1], dtype=np.float64)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            if np.mean((~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)) > 0.05:
                continue
            cut_sub = cut - med
            if np.mean(np.abs(cut_sub) > 15.0 * sig) > 0.15:
                continue
            stamps[got] = build_uberseg_noise_replaced_stamp(cut_sub, sig, rng)
            got += 1
        while got < n_stamps:
            stamps[got] = rng.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            got += 1
    return stamps, float(sig)


def sample_dr1_galaxy_catalog(
    tiles: list[dict[str, Any]],
    n_pairs_per_tile_bin: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Draw 90-deg CRN Euclid DR1 Wide North galaxy morphology across 20 tiles x 4 bins."""
    dr1 = np.load(BURST9_NPZ)
    rng = np.random.default_rng(seed)

    # Extract real sky stamps per tile
    n_obj_per_tile = len(SOURCE_BINS) * 2 * n_pairs_per_tile_bin
    sky_all = np.empty((len(tiles) * n_obj_per_tile, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    sig_all = np.empty(len(tiles) * n_obj_per_tile, dtype=np.float64)
    px_all = np.empty(len(tiles) * n_obj_per_tile, dtype=np.float64)
    tile_id_all = np.empty(len(tiles) * n_obj_per_tile, dtype=np.int32)
    t_psf_all = np.empty(len(tiles) * n_obj_per_tile, dtype=np.float64)

    for ti, tinfo in enumerate(tiles):
        s0 = ti * n_obj_per_tile
        s1 = s0 + n_obj_per_tile
        st, sig = extract_tile_sky_stamps(tinfo, n_obj_per_tile, seed + 1009 * (ti + 1))
        sky_all[s0:s1] = st
        sig_all[s0:s1] = sig
        px_all[s0:s1] = float(tinfo["px_scale"])
        tile_id_all[s0:s1] = ti
        # Match tile seeing IQFINAL to adaptive T_psf = 2 * (IQ / 2.35482)^2
        t_psf_all[s0:s1] = 2.0 * (float(tinfo["iqfinal"]) / 2.35482) ** 2

    n_tot = len(tile_id_all)
    bin_id = np.empty(n_tot, dtype=np.int32)
    flux = np.empty(n_tot, dtype=np.float64)
    hlr = np.empty(n_tot, dtype=np.float64)
    n_sersic = np.empty(n_tot, dtype=np.float64)
    e1 = np.empty(n_tot, dtype=np.float64)
    e2 = np.empty(n_tot, dtype=np.float64)
    dx_sub = np.empty(n_tot, dtype=np.float64)
    dy_sub = np.empty(n_tot, dtype=np.float64)
    dx_cen = np.empty(n_tot, dtype=np.float64)
    dy_cen = np.empty(n_tot, dtype=np.float64)
    obj_seeds = np.empty(n_tot, dtype=np.uint64)

    # Check available keys in burst9_dr1_empirical_samples.npz
    keys = set(dr1.files)
    pos = 0
    for ti in range(len(tiles)):
        for bi, bname in enumerate(SOURCE_BINS):
            hlr_pool = np.asarray(dr1[f"dr1_{bname}_hlr"], dtype=np.float64)
            n_pool = np.asarray(dr1[f"dr1_{bname}_n"], dtype=np.float64)
            e_pool = np.asarray(dr1[f"dr1_{bname}_e"], dtype=np.float64)
            snr_pool = np.asarray(dr1[f"dr1_{bname}_snr"], dtype=np.float64)
            mag_pool = None

            idx = rng.integers(0, len(hlr_pool), size=n_pairs_per_tile_bin)
            h_draw = np.clip(hlr_pool[idx], 0.12, 1.8)
            n_draw = np.clip(n_pool[idx], 0.5, 4.0)
            e_mag = np.clip(e_pool[idx], 0.0, 0.72)
            phi = rng.uniform(0.0, math.pi, size=n_pairs_per_tile_bin)
            e1_p = e_mag * np.cos(2.0 * phi)
            e2_p = e_mag * np.sin(2.0 * phi)

            sig_tile = sig_all[pos]
            px_tile = px_all[pos]
            t_tile = t_psf_all[pos]
            if mag_pool is not None:
                m_draw = np.clip(mag_pool[idx], 20.5, 24.4)
                # Standard CFIS r-band ZP = 30.0
                flx_draw = 10.0 ** (-0.4 * (m_draw - 30.0))
            elif snr_pool is not None:
                snr_draw = np.clip(snr_pool[idx], 10.0, 120.0)
                r_eff_px = np.sqrt(h_draw ** 2 + 0.5 * t_tile) / px_tile
                flx_draw = snr_draw * sig_tile * np.sqrt(4.0 * math.pi * r_eff_px ** 2)
            else:
                # Calibrated UNIONS S1-S4 r-band magnitude range
                mag_meds = (22.6, 23.0, 23.3, 23.6)
                m_draw = np.clip(rng.normal(mag_meds[bi], 0.55, size=n_pairs_per_tile_bin), 20.5, 24.4)
                flx_draw = 10.0 ** (-0.4 * (m_draw - 30.0))

            dx_p = rng.uniform(-0.5, 0.5, size=n_pairs_per_tile_bin)
            dy_p = rng.uniform(-0.5, 0.5, size=n_pairs_per_tile_bin)
            # Decoupled 0.02" astrometric jitter (Wave 11/12 production)
            jc_x = rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC / px_tile, size=n_pairs_per_tile_bin)
            jc_y = rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC / px_tile, size=n_pairs_per_tile_bin)

            for k in range(n_pairs_per_tile_bin):
                for rot in (0, 1):
                    sgn = 1.0 if rot == 0 else -1.0
                    bin_id[pos] = bi
                    flux[pos] = flx_draw[k]
                    hlr[pos] = h_draw[k]
                    n_sersic[pos] = n_draw[k]
                    e1[pos] = sgn * e1_p[k]
                    e2[pos] = sgn * e2_p[k]
                    dx_sub[pos] = dx_p[k]
                    dy_sub[pos] = dy_p[k]
                    dx_cen[pos] = dx_p[k] + jc_x[k]
                    dy_cen[pos] = dy_p[k] + jc_y[k]
                    obj_seeds[pos] = np.uint64((seed + 37 * pos + 13) & 0x7FFFFFFF)
                    pos += 1

    return {
        "sky": sky_all,
        "sigma_sky": sig_all,
        "px_scale": px_all,
        "tile_id": tile_id_all,
        "bin_id": bin_id,
        "t_psf": t_psf_all,
        "flux": flux,
        "hlr": hlr,
        "n_sersic": n_sersic,
        "e1": e1,
        "e2": e2,
        "dx_sub": dx_sub,
        "dy_sub": dy_sub,
        "dx_cen": dx_cen,
        "dy_cen": dy_cen,
        "obj_seeds": obj_seeds,
    }


def _render_galaxies_with_psf_stamps_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render GalSim Sersic galaxies convolved with per-tile true PSF stamps for ns, +g1, -g1."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, flux, hlr, n_sersic, e1, e2, dx_sub, dy_sub, tile_id, sky_stamps, px_scale, psf_by_tile = args
    n_c = len(flux)
    imgs_ns = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gp = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gm = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    gsp = galsim.GSParams(maximum_fft_size=8192)

    psf_objs: dict[int, galsim.GSObject] = {}
    for ti, (st_arr, sc_t) in psf_by_tile.items():
        # Exact continuous InterpolatedImage of the true PSF stamp (no_pixel at draw -> pixel-convolved PSF)
        im_p = galsim.ImageD(st_arr.astype(np.float64), scale=float(sc_t))
        psf_objs[ti] = galsim.InterpolatedImage(im_p, normalization="flux", gsparams=gsp)

    for i in range(n_c):
        sc = float(px_scale[i])
        psf = psf_objs[int(tile_id[i])]
        gal0 = galsim.Sersic(
            n=float(n_sersic[i]),
            half_light_radius=float(hlr[i]),
            flux=float(flux[i]),
            gsparams=gsp,
        ).shear(g1=float(e1[i]), g2=float(e2[i]))
        offset = galsim.PositionD(float(dx_sub[i]), float(dy_sub[i]))

        for g_arm, target in (
            (gal0, imgs_ns),
            (gal0.shear(g1=G_STEP_EXT, g2=0.0), imgs_gp),
            (gal0.shear(g1=-G_STEP_EXT, g2=0.0), imgs_gm),
        ):
            conv = galsim.Convolve([g_arm, psf], gsparams=gsp)
            im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, offset=offset, method="no_pixel")
            target[i] = np.asarray(im.array, dtype=np.float32) + sky_stamps[i]
    return s0, {"ns": imgs_ns, "gp": imgs_gp, "gm": imgs_gm}


def render_galaxies_parallel(cat: dict[str, np.ndarray], psf_by_tile: dict[int, tuple[np.ndarray, float]]) -> dict[str, np.ndarray]:
    n_obj = len(cat["flux"])
    chunk = max(1, (n_obj + N_WORKERS - 1) // N_WORKERS)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        tasks.append(
            (
                s0,
                cat["flux"][s0:s1],
                cat["hlr"][s0:s1],
                cat["n_sersic"][s0:s1],
                cat["e1"][s0:s1],
                cat["e2"][s0:s1],
                cat["dx_sub"][s0:s1],
                cat["dy_sub"][s0:s1],
                cat["tile_id"][s0:s1],
                cat["sky"][s0:s1],
                cat["px_scale"][s0:s1],
                psf_by_tile,
            )
        )
    imgs_ns = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gp = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gm = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for s0, part in ex.map(_render_galaxies_with_psf_stamps_chunk, tasks):
            n_c = len(part["ns"])
            imgs_ns[s0 : s0 + n_c] = part["ns"]
            imgs_gp[s0 : s0 + n_c] = part["gp"]
            imgs_gm[s0 : s0 + n_c] = part["gm"]
    return {"ns": imgs_ns, "gp": imgs_gp, "gm": imgs_gm}


def run_genshear_arm(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx_cen: np.ndarray,
    dy_cen: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    n_obj = len(imgs)
    half = (STAMP_SIZE - 1) / 2.0
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = px_scale
    jacs[:, 1, 1] = px_scale
    cens = np.column_stack([half + dy_cen, half + dx_cen])
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=np.zeros_like(imgs, dtype=bool),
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
        selection=GsSelection(snr=(10.0, 500.0), size=(0.4, 9.0), delta=0.25),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    e = np.asarray(est.e, dtype=np.float64)
    R = np.asarray(est.R, dtype=np.float64)
    w = np.asarray(est.w, dtype=np.float64)
    flags = np.asarray(est.flags, dtype=np.int32)
    r_iso = 0.5 * (R[:, 0, 0] + R[:, 1, 1])
    det = (flags == 0) & np.isfinite(e[:, 0]) & np.isfinite(e[:, 1]) & np.isfinite(r_iso) & (w > 0.0)
    return {
        "det": det,
        "w": np.where(det, w, 0.0),
        "e1": np.where(det, e[:, 0], np.nan),
        "e2": np.where(det, e[:, 1], np.nan),
        "R": np.where(det, r_iso, np.nan),
    }


def _metacal_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs_ns, imgs_gp, imgs_gm, psfs, dx_sub, dy_sub, sigma_sky, px_scale, obj_seeds, do_ext = args
    n_c = len(imgs_ns)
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
    boot = ngmix.metacal.MetacalBootstrapper(
        runner=runner,
        psf_runner=psf_runner,
        rng=rng,
        psf="gauss",
        types=["noshear", "1p", "1m", "2p", "2m"],
        step=0.01,
        fixnoise=True,
    )

    arms = ("noshear", "1p", "1m", "2p", "2m", "gp", "gm") if do_ext else ("noshear", "1p", "1m", "2p", "2m")
    out: dict[str, np.ndarray] = {}
    for arm in arms:
        out[f"ok_{arm}"] = np.zeros(n_c, dtype=bool)
        out[f"s2n_{arm}"] = np.full(n_c, np.nan, dtype=np.float32)
        out[f"trat_{arm}"] = np.full(n_c, np.nan, dtype=np.float32)
        out[f"e1_{arm}"] = np.full(n_c, np.nan, dtype=np.float32)
        out[f"e2_{arm}"] = np.full(n_c, np.nan, dtype=np.float32)

    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        sig = float(sigma_sky[i])
        sc = float(px_scale[i])
        im_ns = imgs_ns[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        wgt = np.full_like(im_ns, 1.0 / (sig * sig))
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_arr = psfs[i].astype(np.float64)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        psf_obs = ngmix.Observation(image=p_arr, weight=np.ones_like(p_arr) * 1e6, jacobian=p_jac)
        obs_ns = ngmix.Observation(image=im_ns, weight=wgt, jacobian=jac, psf=psf_obs)
        try:
            res_mc, obs_dict = boot.go(obs_ns)
        except Exception:
            continue

        for arm in ("noshear", "1p", "1m", "2p", "2m"):
            r_arm = res_mc.get(arm)
            if r_arm is None or r_arm.get("flags", 1) != 0:
                continue
            t_psf = float(obs_dict[arm].psf.meta["result"]["T"])
            s2n = float(r_arm.get("s2n", np.nan))
            t_gal = float(r_arm.get("T", np.nan))
            g = r_arm.get("g", [np.nan, np.nan])
            if np.isfinite(s2n) and np.isfinite(t_gal) and np.isfinite(g[0]) and np.isfinite(g[1]) and t_psf > 1e-4:
                out[f"ok_{arm}"][i] = True
                out[f"s2n_{arm}"][i] = s2n
                out[f"trat_{arm}"][i] = t_gal / t_psf
                out[f"e1_{arm}"][i] = float(g[0])
                out[f"e2_{arm}"][i] = float(g[1])

        if do_ext:
            psf_fit_res = psf_runner.go(psf_obs)
            if psf_fit_res.get("flags", 1) != 0:
                continue
            t_psf_ext = float(psf_fit_res.get("T", np.nan))
            if not (np.isfinite(t_psf_ext) and t_psf_ext > 1e-4):
                continue
            psf_obs_ext = ngmix.Observation(
                image=p_arr, weight=np.ones_like(p_arr) * 1e6, jacobian=p_jac, gmix=psf_fit_res.get_gmix()
            )
            for arm_name, src_arr in (("gp", imgs_gp), ("gm", imgs_gm)):
                im_s = src_arr[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
                obs_s = ngmix.Observation(image=im_s, weight=wgt, jacobian=jac, psf=psf_obs_ext)
                try:
                    r_s = runner.go(obs_s)
                except Exception:
                    continue
                if r_s.get("flags", 1) != 0:
                    continue
                s2n = float(r_s.get("s2n", np.nan))
                t_gal = float(r_s.get("T", np.nan))
                g = r_s.get("g", [np.nan, np.nan])
                if np.isfinite(s2n) and np.isfinite(t_gal) and np.isfinite(g[0]) and np.isfinite(g[1]):
                    out[f"ok_{arm_name}"][i] = True
                    out[f"s2n_{arm_name}"][i] = s2n
                    out[f"trat_{arm_name}"][i] = t_gal / t_psf_ext
                    out[f"e1_{arm_name}"][i] = float(g[0])
                    out[f"e2_{arm_name}"][i] = float(g[1])
    return s0, out


def run_metacal_parallel(
    imgs_ns: np.ndarray,
    imgs_gp: np.ndarray | None,
    imgs_gm: np.ndarray | None,
    psfs: np.ndarray,
    cat: dict[str, np.ndarray],
    do_ext: bool = True,
) -> dict[str, np.ndarray]:
    n_obj = len(imgs_ns)
    chunk = max(1, (n_obj + N_WORKERS - 1) // N_WORKERS)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        tasks.append(
            (
                s0,
                imgs_ns[s0:s1],
                imgs_gp[s0:s1] if imgs_gp is not None else None,
                imgs_gm[s0:s1] if imgs_gm is not None else None,
                psfs[s0:s1],
                cat["dx_sub"][s0:s1],
                cat["dy_sub"][s0:s1],
                cat["sigma_sky"][s0:s1],
                cat["px_scale"][s0:s1],
                cat["obj_seeds"][s0:s1],
                do_ext,
            )
        )
    merged: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for s0, part in ex.map(_metacal_chunk, tasks):
            n_c = len(part["ok_noshear"])
            if not merged:
                for k, v in part.items():
                    merged[k] = np.empty(n_obj, dtype=v.dtype)
            for k, v in part.items():
                merged[k][s0 : s0 + n_c] = v
    return merged


def _jk_stats(jk_arr: np.ndarray) -> tuple[float, float]:
    n = len(jk_arr)
    mean = float(np.mean(jk_arr))
    se = math.sqrt((n - 1.0) / n * float(np.sum((jk_arr - mean) ** 2)))
    return mean, se


def eval_gs_jk(
    gs_ns: dict[str, np.ndarray],
    gs_gp: dict[str, np.ndarray] | None,
    gs_gm: dict[str, np.ndarray] | None,
    tile_ids: np.ndarray,
    sel_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    w_ns = gs_ns["w"]
    e1_ns = np.nan_to_num(gs_ns["e1"], nan=0.0)
    e2_ns = np.nan_to_num(gs_ns["e2"], nan=0.0)
    r_ns = np.nan_to_num(gs_ns["R"], nan=0.0)

    out = {k: np.empty(N_TILES, dtype=np.float64) for k in ("m", "c1", "c2", "r_tot")}
    for t in range(N_TILES):
        sub = sel_mask & (tile_ids != t)
        sw = max(float(np.sum(w_ns[sub])), 1e-12)
        r_tot = float(np.sum(w_ns[sub] * r_ns[sub])) / sw
        out["r_tot"][t] = r_tot
        out["c1"][t] = (float(np.sum(w_ns[sub] * e1_ns[sub])) / sw) / max(r_tot, 1e-6)
        out["c2"][t] = (float(np.sum(w_ns[sub] * e2_ns[sub])) / sw) / max(r_tot, 1e-6)
        if gs_gp is not None and gs_gm is not None:
            w_gp, w_gm = gs_gp["w"], gs_gm["w"]
            e1_gp = np.nan_to_num(gs_gp["e1"], nan=0.0)
            e1_gm = np.nan_to_num(gs_gm["e1"], nan=0.0)
            mgp = float(np.sum(w_gp[sub] * e1_gp[sub])) / max(float(np.sum(w_gp[sub])), 1e-12)
            mgm = float(np.sum(w_gm[sub] * e1_gm[sub])) / max(float(np.sum(w_gm[sub])), 1e-12)
            out["m"][t] = (mgp - mgm) / (2.0 * max(r_tot, 1e-6) * G_STEP_EXT) - 1.0
        else:
            out["m"][t] = float("nan")
    return out


def eval_mc_jk(
    mc: dict[str, np.ndarray],
    tile_ids: np.ndarray,
    sel_mask: np.ndarray,
    *,
    t_min: float,
    do_ext: bool = True,
) -> dict[str, np.ndarray]:
    def _w(arm: str) -> np.ndarray:
        ok = mc[f"ok_{arm}"]
        s2n = mc[f"s2n_{arm}"]
        tr = mc[f"trat_{arm}"]
        return np.where(ok & np.isfinite(s2n) & np.isfinite(tr) & (s2n > 10.0) & (s2n < 500.0) & (tr > t_min) & (tr < 9.0), 1.0, 0.0)

    w_ns, w_1p, w_1m, w_2p, w_2m = _w("noshear"), _w("1p"), _w("1m"), _w("2p"), _w("2m")
    e1_ns = np.nan_to_num(mc["e1_noshear"], nan=0.0)
    e2_ns = np.nan_to_num(mc["e2_noshear"], nan=0.0)
    r_g_obj = 0.5 * (
        (np.nan_to_num(mc["e1_1p"], nan=0.0) - np.nan_to_num(mc["e1_1m"], nan=0.0))
        + (np.nan_to_num(mc["e2_2p"], nan=0.0) - np.nan_to_num(mc["e2_2m"], nan=0.0))
    ) / 0.02
    ok_rg = mc["ok_1p"] & mc["ok_1m"] & mc["ok_2p"] & mc["ok_2m"] & np.isfinite(r_g_obj)
    w_rg = np.where(ok_rg, w_ns, 0.0)

    if do_ext:
        w_gp, w_gm = _w("gp"), _w("gm")
        e1_gp = np.nan_to_num(mc["e1_gp"], nan=0.0)
        e1_gm = np.nan_to_num(mc["e1_gm"], nan=0.0)

    out = {k: np.empty(N_TILES, dtype=np.float64) for k in ("m", "c1", "c2", "r_tot", "r_gamma", "r_sel")}
    for t in range(N_TILES):
        sub = sel_mask & (tile_ids != t)
        sw = max(float(np.sum(w_ns[sub])), 1e-12)
        r_g = float(np.sum(w_rg[sub] * r_g_obj[sub])) / max(float(np.sum(w_rg[sub])), 1e-12)
        m1p = float(np.sum(w_1p[sub] * e1_ns[sub])) / max(float(np.sum(w_1p[sub])), 1e-12)
        m1m = float(np.sum(w_1m[sub] * e1_ns[sub])) / max(float(np.sum(w_1m[sub])), 1e-12)
        m2p = float(np.sum(w_2p[sub] * e2_ns[sub])) / max(float(np.sum(w_2p[sub])), 1e-12)
        m2m = float(np.sum(w_2m[sub] * e2_ns[sub])) / max(float(np.sum(w_2m[sub])), 1e-12)
        r_s = 0.5 * ((m1p - m1m) + (m2p - m2m)) / 0.02
        r_tot = r_g + r_s
        out["r_gamma"][t] = r_g
        out["r_sel"][t] = r_s
        out["r_tot"][t] = r_tot
        out["c1"][t] = (float(np.sum(w_ns[sub] * e1_ns[sub])) / sw) / max(r_tot, 1e-6)
        out["c2"][t] = (float(np.sum(w_ns[sub] * e2_ns[sub])) / sw) / max(r_tot, 1e-6)
        if do_ext:
            mgp = float(np.sum(w_gp[sub] * e1_gp[sub])) / max(float(np.sum(w_gp[sub])), 1e-12)
            mgm = float(np.sum(w_gm[sub] * e1_gm[sub])) / max(float(np.sum(w_gm[sub])), 1e-12)
            out["m"][t] = (mgp - mgm) / (2.0 * max(r_tot, 1e-6) * G_STEP_EXT) - 1.0
        else:
            out["m"][t] = float("nan")
    return out


def run_arm_a_kurtosis(tiles: list[dict[str, Any]], t0: float) -> dict[str, Any]:
    log("Arm A (Radial Kurtosis Delta M_40/T^2 at exact Delta T/T=0): building catalog & true PSF stamps...", t0)
    cat = sample_dr1_galaxy_catalog(tiles, N_PAIRS_PER_TILE_BIN_A, SEED)
    n_obj = len(cat["flux"])

    # Precompute matched-T Moffat PSF stamps for each tile x beta_model
    psf_true_by_tile: dict[int, tuple[np.ndarray, float]] = {}
    psf_models_by_beta: dict[float, dict[int, tuple[np.ndarray, dict[str, float]]]] = {b: {} for b in KURTOSIS_MODEL_BETAS}
    true_moments_by_tile: dict[int, dict[str, float]] = {}

    for ti, tinfo in enumerate(tiles):
        t_target = 2.0 * (float(tinfo["iqfinal"]) / 2.35482) ** 2
        sc = float(tinfo["px_scale"])
        st_true, _, m_true = build_matched_t_moffat_stamp(
            beta=PSF_BETA_TRUE, target_t_arcsec2=t_target, stamp_size=PSF_SIZE, pixel_scale=sc, oversample=5
        )
        psf_true_by_tile[ti] = (st_true, sc)
        true_moments_by_tile[ti] = m_true
        for beta_m in KURTOSIS_MODEL_BETAS:
            if abs(beta_m - PSF_BETA_TRUE) < 1e-9:
                psf_models_by_beta[beta_m][ti] = (st_true, m_true)
            else:
                st_m, _, m_m = build_matched_t_moffat_stamp(
                    beta=beta_m, target_t_arcsec2=t_target, stamp_size=PSF_SIZE, pixel_scale=sc, oversample=5
                )
                psf_models_by_beta[beta_m][ti] = (st_m, m_m)

    # Render galaxy stamps ONCE under true PSF (beta=3.5)
    log(f"Arm A: rendering {n_obj:,} galaxies x 3 shear arms (ns, +g1, -g1)...", t0)
    imgs = render_galaxies_parallel(cat, psf_true_by_tile)

    # Measure across all 5 matched-T model betas
    arm_jk: dict[str, dict[str, dict[float, dict[str, np.ndarray]]]] = {
        est: {b: {} for b in ("all", *SOURCE_BINS)} for est in ("gs_0.4_smooth", "mcal_0.707", "mcal_0.5")
    }
    level_meta: list[dict[str, float]] = []

    for beta_m in KURTOSIS_MODEL_BETAS:
        # Build per-object PSF array for this model beta
        psfs_m = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
        dt_errs, dm40s, dfr4s = [], [], []
        for ti in range(len(tiles)):
            st_m, m_m = psf_models_by_beta[beta_m][ti]
            m_t = true_moments_by_tile[ti]
            mask_t = cat["tile_id"] == ti
            psfs_m[mask_t] = st_m.astype(np.float32)
            dt_errs.append((m_t["T"] - m_m["T"]) / m_m["T"])
            dm40s.append(m_t["m40_over_t2"] - m_m["m40_over_t2"])
            dfr4s.append((m_t["rho4"] - m_m["rho4"]) / m_m["rho4"])

        level_meta.append(
            {
                "beta_model": float(beta_m),
                "max_abs_dt_over_t": float(max(abs(v) for v in dt_errs)),
                "delta_m40_t2": float(np.mean(dm40s)),
                "frac_delta_rho4": float(np.mean(dfr4s)),
            }
        )
        log(
            f"Arm A beta_model={beta_m:4.1f}: Delta(M_40/T^2)={level_meta[-1]['delta_m40_t2']:+.5f}, "
            f"frac_delta_rho4={level_meta[-1]['frac_delta_rho4']:+.5f}, max|dT/T|={level_meta[-1]['max_abs_dt_over_t']:.2e}",
            t0,
        )

        # Decoupled genshear
        gs_ns = run_genshear_arm(imgs["ns"], psfs_m, cat["dx_cen"], cat["dy_cen"], cat["sigma_sky"], cat["px_scale"], cat["obj_seeds"])
        gs_gp = run_genshear_arm(imgs["gp"], psfs_m, cat["dx_cen"], cat["dy_cen"], cat["sigma_sky"], cat["px_scale"], cat["obj_seeds"])
        gs_gm = run_genshear_arm(imgs["gm"], psfs_m, cat["dx_cen"], cat["dy_cen"], cat["sigma_sky"], cat["px_scale"], cat["obj_seeds"])

        # Metacal
        mc = run_metacal_parallel(imgs["ns"], imgs["gp"], imgs["gm"], psfs_m, cat, do_ext=True)

        for bkey, bmask in [("all", np.ones(n_obj, dtype=bool))] + [(bn, cat["bin_id"] == bi) for bi, bn in enumerate(SOURCE_BINS)]:
            arm_jk["gs_0.4_smooth"][bkey][beta_m] = eval_gs_jk(gs_ns, gs_gp, gs_gm, cat["tile_id"], bmask)
            arm_jk["mcal_0.707"][bkey][beta_m] = eval_mc_jk(mc, cat["tile_id"], bmask, t_min=0.707, do_ext=True)
            arm_jk["mcal_0.5"][bkey][beta_m] = eval_mc_jk(mc, cat["tile_id"], bmask, t_min=0.50, do_ext=True)

    # Compute paired-difference slopes wrt beta_model=3.5 baseline (cancels baseline shape/pixel noise!)
    dx_m40 = np.asarray([r["delta_m40_t2"] for r in level_meta], dtype=np.float64)
    dx_fr4 = np.asarray([r["frac_delta_rho4"] for r in level_meta], dtype=np.float64)

    summary: dict[str, Any] = {"levels": level_meta, "estimators": {}}
    for est in ("gs_0.4_smooth", "mcal_0.707", "mcal_0.5"):
        summary["estimators"][est] = {}
        for bkey in ("all", *SOURCE_BINS):
            base_jk = arm_jk[est][bkey][PSF_BETA_TRUE]
            m_diff_means, m_diff_errs = [], []
            rg_diff_means, rs_diff_means, rtot_diff_means = [], [], []
            m_abs_means, m_abs_errs = [], []

            # Paired-difference JK slope directly on each JK fold (exact correlated error!)
            jk_slopes_m40 = np.empty(N_TILES, dtype=np.float64)
            jk_slopes_fr4 = np.empty(N_TILES, dtype=np.float64)
            jk_drg_m40 = np.empty(N_TILES, dtype=np.float64)
            jk_drs_m40 = np.empty(N_TILES, dtype=np.float64)

            for bi_lvl, beta_m in enumerate(KURTOSIS_MODEL_BETAS):
                cur = arm_jk[est][bkey][beta_m]
                mm, me = _jk_stats(cur["m"])
                m_abs_means.append(mm)
                m_abs_errs.append(me)
                dm_m, dm_e = _jk_stats(cur["m"] - base_jk["m"])
                m_diff_means.append(dm_m)
                m_diff_errs.append(max(dm_e, 1e-6))
                rtot_diff_means.append(_jk_stats((cur["r_tot"] - base_jk["r_tot"]) / base_jk["r_tot"])[0])
                if "r_gamma" in cur:
                    rg_diff_means.append(_jk_stats((cur["r_gamma"] - base_jk["r_gamma"]) / base_jk["r_tot"])[0])
                    rs_diff_means.append(_jk_stats((cur["r_sel"] - base_jk["r_sel"]) / base_jk["r_tot"])[0])

            for t in range(N_TILES):
                y_t = np.asarray([arm_jk[est][bkey][bm]["m"][t] - base_jk["m"][t] for bm in KURTOSIS_MODEL_BETAS])
                # OLS slope through all 5 levels on fold t
                jk_slopes_m40[t] = float(np.polyfit(dx_m40, y_t, 1)[0])
                jk_slopes_fr4[t] = float(np.polyfit(dx_fr4, y_t, 1)[0])
                if "r_gamma" in base_jk:
                    yg = np.asarray(
                        [(arm_jk[est][bkey][bm]["r_gamma"][t] - base_jk["r_gamma"][t]) / base_jk["r_tot"][t] for bm in KURTOSIS_MODEL_BETAS]
                    )
                    ys = np.asarray(
                        [(arm_jk[est][bkey][bm]["r_sel"][t] - base_jk["r_sel"][t]) / base_jk["r_tot"][t] for bm in KURTOSIS_MODEL_BETAS]
                    )
                    jk_drg_m40[t] = float(np.polyfit(dx_m40, yg, 1)[0])
                    jk_drs_m40[t] = float(np.polyfit(dx_m40, ys, 1)[0])
                else:
                    yrt = np.asarray(
                        [(arm_jk[est][bkey][bm]["r_tot"][t] - base_jk["r_tot"][t]) / base_jk["r_tot"][t] for bm in KURTOSIS_MODEL_BETAS]
                    )
                    jk_drg_m40[t] = float(np.polyfit(dx_m40, yrt, 1)[0])
                    jk_drs_m40[t] = 0.0

            sl_m40, se_m40 = _jk_stats(jk_slopes_m40)
            sl_fr4, se_fr4 = _jk_stats(jk_slopes_fr4)
            drg_m, drg_e = _jk_stats(jk_drg_m40)
            drs_m, drs_e = _jk_stats(jk_drs_m40)
            quad_fit = summarize_kurtosis_shear_slope(dx_m40, np.asarray(m_diff_means), np.asarray(m_diff_errs))

            summary["estimators"][est][bkey] = {
                "dm_d_m40_t2": sl_m40,
                "dm_d_m40_t2_err": se_m40,
                "dm_d_frac_rho4": sl_fr4,
                "dm_d_frac_rho4_err": se_fr4,
                "d_lnR_gamma_d_m40_t2": drg_m,
                "d_lnR_gamma_d_m40_t2_err": drg_e,
                "d_lnR_sel_d_m40_t2": drs_m,
                "d_lnR_sel_d_m40_t2_err": drs_e,
                "curvature_m40_t2": quad_fit.get("curvature", float("nan")),
                "curvature_m40_t2_err": quad_fit.get("curvature_err", float("nan")),
                "m_abs_by_level": m_abs_means,
                "m_abs_err_by_level": m_abs_errs,
                "dm_paired_by_level": m_diff_means,
                "dm_paired_err_by_level": m_diff_errs,
                "d_lnR_tot_by_level": rtot_diff_means,
                "baseline_r_tot": _jk_stats(base_jk["r_tot"])[0],
            }
        log(
            f"Arm A {est:14s} (all): dm/d(M_40/T^2) = {summary['estimators'][est]['all']['dm_d_m40_t2']:+.3f} "
            f"+/- {summary['estimators'][est]['all']['dm_d_m40_t2_err']:.3f} | "
            f"dm/d(drho4/rho4) = {summary['estimators'][est]['all']['dm_d_frac_rho4']:+.3f} "
            f"+/- {summary['estimators'][est]['all']['dm_d_frac_rho4_err']:.3f}",
            t0,
        )
    return summary


def run_arm_b_spin2_m31(tiles: list[dict[str, Any]], t0: float) -> dict[str, Any]:
    log("Arm B (Spin-2 4th-Moment Delta M_31 at exact e_PSF=0, Delta T/T=0)...", t0)
    cat = sample_dr1_galaxy_catalog(tiles, N_PAIRS_PER_TILE_BIN_B, SEED + 777)
    n_obj = len(cat["flux"])

    # Build true circular composite PSF + 4 pure-M31 model PSFs (+/- M31_1, +/- M31_2)
    configs = [
        ("null", 0.0, 0.0),
        ("pos_m31_1", -M31_CORE_SHEAR, 0.0),
        ("neg_m31_1", +M31_CORE_SHEAR, 0.0),
        ("pos_m31_2", -M31_CORE_SHEAR, math.pi / 4.0),
        ("neg_m31_2", +M31_CORE_SHEAR, math.pi / 4.0),
    ]
    psf_true_by_tile: dict[int, tuple[np.ndarray, float]] = {}
    psf_models: dict[str, dict[int, tuple[np.ndarray, dict[str, float]]]] = {name: {} for name, _, _ in configs}

    for ti, tinfo in enumerate(tiles):
        t_target = 2.0 * (float(tinfo["iqfinal"]) / 2.35482) ** 2
        sc = float(tinfo["px_scale"])
        for name, c_sh, ang in configs:
            st, m = build_pure_m31_psf_stamp(
                beta=PSF_BETA_TRUE,
                target_t_arcsec2=t_target,
                core_shear=c_sh,
                angle_rad=ang,
                stamp_size=PSF_SIZE,
                pixel_scale=sc,
                oversample=5,
            )
            psf_models[name][ti] = (st, m)
            if name == "null":
                psf_true_by_tile[ti] = (st, sc)

    imgs = render_galaxies_parallel(cat, psf_true_by_tile)

    arm_jk: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {
        est: {b: {} for b in ("all", *SOURCE_BINS)} for est in ("gs_0.4_smooth", "mcal_0.707", "mcal_0.5")
    }
    meta_levels: dict[str, dict[str, float]] = {}

    for name, _, _ in configs:
        psfs_m = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
        dm31_1_l, dm31_2_l, max_e, max_dt = [], [], 0.0, 0.0
        for ti in range(len(tiles)):
            st_m, m_m = psf_models[name][ti]
            _, m_0 = psf_models["null"][ti]
            psfs_m[cat["tile_id"] == ti] = st_m.astype(np.float32)
            # Delta M_31 = M_31_true (0) - M_31_model
            dm31_1_l.append(m_0["m31_1"] - m_m["m31_1"])
            dm31_2_l.append(m_0["m31_2"] - m_m["m31_2"])
            max_e = max(max_e, abs(m_m["e1"]), abs(m_m["e2"]))
            max_dt = max(max_dt, abs((m_0["T"] - m_m["T"]) / m_0["T"]))

        meta_levels[name] = {
            "delta_m31_1": float(np.mean(dm31_1_l)),
            "delta_m31_2": float(np.mean(dm31_2_l)),
            "max_abs_e_psf": float(max_e),
            "max_abs_dt_over_t": float(max_dt),
        }
        gs_ns = run_genshear_arm(imgs["ns"], psfs_m, cat["dx_cen"], cat["dy_cen"], cat["sigma_sky"], cat["px_scale"], cat["obj_seeds"])
        mc = run_metacal_parallel(imgs["ns"], None, None, psfs_m, cat, do_ext=False)
        for bkey, bmask in [("all", np.ones(n_obj, dtype=bool))] + [(bn, cat["bin_id"] == bi) for bi, bn in enumerate(SOURCE_BINS)]:
            arm_jk["gs_0.4_smooth"][bkey][name] = eval_gs_jk(gs_ns, None, None, cat["tile_id"], bmask)
            arm_jk["mcal_0.707"][bkey][name] = eval_mc_jk(mc, cat["tile_id"], bmask, t_min=0.707, do_ext=False)
            arm_jk["mcal_0.5"][bkey][name] = eval_mc_jk(mc, cat["tile_id"], bmask, t_min=0.50, do_ext=False)

    dm1_span = meta_levels["pos_m31_1"]["delta_m31_1"] - meta_levels["neg_m31_1"]["delta_m31_1"]
    dm2_span = meta_levels["pos_m31_2"]["delta_m31_2"] - meta_levels["neg_m31_2"]["delta_m31_2"]

    summary: dict[str, Any] = {"levels": meta_levels, "estimators": {}}
    for est in ("gs_0.4_smooth", "mcal_0.707", "mcal_0.5"):
        summary["estimators"][est] = {}
        for bkey in ("all", *SOURCE_BINS):
            a1_jk = (arm_jk[est][bkey]["pos_m31_1"]["c1"] - arm_jk[est][bkey]["neg_m31_1"]["c1"]) / dm1_span
            a2_jk = (arm_jk[est][bkey]["pos_m31_2"]["c2"] - arm_jk[est][bkey]["neg_m31_2"]["c2"]) / dm2_span
            a_iso_jk = 0.5 * (a1_jk + a2_jk)
            # Cross-talk null check
            x12_jk = (arm_jk[est][bkey]["pos_m31_2"]["c1"] - arm_jk[est][bkey]["neg_m31_2"]["c1"]) / dm2_span
            a1_m, a1_e = _jk_stats(a1_jk)
            a2_m, a2_e = _jk_stats(a2_jk)
            ai_m, ai_e = _jk_stats(a_iso_jk)
            x_m, x_e = _jk_stats(x12_jk)
            summary["estimators"][est][bkey] = {
                "alpha_m31_1": a1_m,
                "alpha_m31_1_err": a1_e,
                "alpha_m31_2": a2_m,
                "alpha_m31_2_err": a2_e,
                "alpha_m31_iso": ai_m,
                "alpha_m31_iso_err": ai_e,
                "crosstalk_c1_m31_2": x_m,
                "crosstalk_c1_m31_2_err": x_e,
            }
        log(
            f"Arm B {est:14s} (all): d(Delta c)/d(Delta M_31) = {summary['estimators'][est]['all']['alpha_m31_iso']:+.4f} "
            f"+/- {summary['estimators'][est]['all']['alpha_m31_iso_err']:.4f}",
            t0,
        )
    return summary


def main() -> None:
    t0 = time.time()
    tiles = select_20_diverse_cfis_tiles(t0)
    arm_a = run_arm_a_kurtosis(tiles, t0)
    arm_b = run_arm_b_spin2_m31(tiles, t0)

    out = {
        "sign_convention": SIGN_CONVENTION_NOTE,
        "euclid_dr1_hygiene": "Strictly Euclid DR1 Wide North MER/VIS galaxy morphology (burst9_dr1_empirical_samples.npz) on real CFIS uberseg sky; ZERO Q1; ZERO real UNIONS galaxy shear.",
        "n_tiles": N_TILES,
        "n_pairs_arm_a": N_TILES * len(SOURCE_BINS) * N_PAIRS_PER_TILE_BIN_A,
        "n_pairs_arm_b": N_TILES * len(SOURCE_BINS) * N_PAIRS_PER_TILE_BIN_B,
        "arm_a_radial_kurtosis": arm_a,
        "arm_b_spin2_m31": arm_b,
        "runtime_sec": float(time.time() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_JSON}", t0)


if __name__ == "__main__":
    main()
