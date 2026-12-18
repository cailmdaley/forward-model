#!/usr/bin/env python3
"""River 1 Wave 20 (Stage 1): Real-Sky Euclid DR1 Balrog Observing-Condition
Benchmark (24-Tile Real UNIONS CFIS Envelope + Controlled CRN Seeing & n_exp
Stress-Arms) for Unified UNIONS v2.2+ gs_0.4_smooth vs mcal_0.707 + psfex_tuned.

Strictly Euclid DR1-only + PSF stars + observing-condition maps + synthetic /
injected Balrog mocks (ZERO real UNIONS galaxy shear, ZERO unblinded cosmology,
ZERO Euclid Q1).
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
import h5py
import healpy as hp
import ngmix
import ngmix.metacal
import numpy as np
from scipy import ndimage

from narcissus.observe.unions_spatial_m_closure import (
    N_TOMO_BINS,
    PSF_BETA_CFIS,
    TOMO_BINS,
    T_from_moffat_fwhm,
    W17_PSF_MODELS,
    W18_FIXA_COH_MED_MAS,
    W18_FIXA_SCATTER_MAS,
    chromatic_dT_over_T_2col_correction,
    chromatic_dT_over_T_true,
    moffat_fwhm_from_T,
    quadratic_smooth_weight_np,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
BURST11_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
MULTIBAND_H5 = Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5")

OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w20_balrog_obs_cond.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w20_balrog_obs_cond.json")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PIXEL_SCALE_NOMINAL = 0.18577
G_TRUE = 0.02
MEAN_SINGLE_EXPTIME_S = 148.8  # Real UNIONS v2 mean single-exposure time (s)
SEED = 2026121820

SEEING_LADDER_ARCSEC = (0.52, 0.62, 0.72, 0.82, 0.92)
NEXP_LADDER = (1.0, 3.0, 5.0)
BLEND_FRAC_BY_BIN = (0.14, 0.17, 0.20, 0.23)


def log(*args: object) -> None:
    print(f"[r1w20-balrog {time.strftime('%H:%M:%S')}]", *args, flush=True)


def lookup_tile_star_density(ras: np.ndarray, decs: np.ndarray) -> np.ndarray:
    """Look up real UNIONS HEALPix star_density (nside=1024) at tile (RA, Dec)."""
    with h5py.File(MULTIBAND_H5, "r") as hf:
        pix = hf["pix"][:]
        nside = int(hf.attrs["nside"])
        fnames = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]
        s_idx = fnames.index("star_density")
        s_vals = hf["features"][:, s_idx].astype(np.float64)
    npix_full = hp.nside2npix(nside)
    full = np.full(npix_full, np.nan, dtype=np.float64)
    full[pix] = s_vals
    med_s = float(np.nanmedian(s_vals))

    out = np.full(len(ras), med_s, dtype=np.float64)
    for i, (ra, dec) in enumerate(zip(ras, decs)):
        theta = np.deg2rad(90.0 - float(dec))
        phi = np.deg2rad(float(ra))
        vec = hp.ang2vec(theta, phi)
        disc = hp.query_disc(nside, vec, np.deg2rad(0.25))
        vals = full[disc]
        ok = np.isfinite(vals)
        if np.any(ok):
            out[i] = float(np.median(vals[ok]))
    return out


def select_diverse_unions_tiles(n_tiles: int = 24, min_yyy: int = 292) -> list[dict[str, Any]]:
    """Select diverse real UNIONS CFIS MegaCam r-band tiles spanning IQFINAL and EXPTIME."""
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
            exptime = float(hdr.get("EXPTIME", np.nan))
            ra = float(hdr["CRVAL1"])
            dec = float(hdr["CRVAL2"])
            sat = float(hdr.get("SATURATE", 9000.0))
            cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
            cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
            px_scale = float(math.sqrt(cd11 * cd22) * 3600.0)
            n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (
            math.isfinite(iq)
            and 0.48 <= iq <= 1.00
            and math.isfinite(exptime)
            and 100.0 <= exptime <= 3000.0
            and n1 >= 9000
            and n2 >= 9000
        ):
            continue
        candidates.append(
            {
                "tile_id": f"{parts[1]}.{parts[2]}",
                "path": str(tf),
                "ra": ra,
                "dec": dec,
                "iqfinal": iq,
                "exptime": exptime,
                "n_exp": max(exptime / MEAN_SINGLE_EXPTIME_S, 1.0),
                "saturate": sat,
                "pixel_scale": px_scale,
                "naxis1": n1,
                "naxis2": n2,
            }
        )
    candidates.sort(key=lambda d: (d["iqfinal"], d["exptime"], d["tile_id"]))
    idx = np.linspace(0, len(candidates) - 1, min(n_tiles, len(candidates)), dtype=int)
    selected = [candidates[i] for i in idx]
    ras = np.array([d["ra"] for d in selected])
    decs = np.array([d["dec"] for d in selected])
    rhos = lookup_tile_star_density(ras, decs)
    for info, rho in zip(selected, rhos):
        info["rho_star"] = float(rho)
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
    half = STAMP_SIZE // 2
    med = tile_info["sky_med_adu"]
    sat = tile_info["saturate"]
    n1, n2 = tile_info["naxis1"], tile_info["naxis2"]
    stamps = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    masks = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    with fits.open(tile_info["path"], memmap=True) as hdul:
        img = hdul[0].data
        got = 0
        tries = 0
        while got < n_pairs and tries < n_pairs * 25:
            tries += 1
            cy = int(rng.integers(500 + half, n2 - 500 - half))
            cx = int(rng.integers(500 + half, n1 - 500 - half))
            cut = np.asarray(
                img[cy - half : cy + half + 1, cx - half : cx + half + 1],
                dtype=np.float32,
            )
            bad = (~np.isfinite(cut)) | (cut == 0.0) | (cut >= 0.9 * sat)
            if np.mean(bad) > 0.05:
                continue
            cut_sub = np.where(bad, 0.0, cut - med)
            if np.max(np.abs(cut_sub[half - 4 : half + 5, half - 4 : half + 5])) > 80.0 * tile_info["sigma_sky_adu"]:
                continue
            stamps[got] = cut_sub
            masks[got] = bad
            got += 1
        while got < n_pairs:
            stamps[got] = rng.normal(0.0, tile_info["sigma_sky_adu"], size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            masks[got] = False
            got += 1
    return stamps, masks


def run_gs_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    n_obj = len(imgs)
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = px_scale
    jacs[:, 1, 1] = px_scale
    cens = np.column_stack([cen_y, cen_x])
    mks = np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=mks,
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


def run_mcal_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx_sub: np.ndarray,
    dy_sub: np.ndarray,
    sig_sky: np.ndarray,
    px_scale: np.ndarray,
    seeds: np.ndarray,
    *,
    compute_internal_response: bool = False,
) -> dict[str, np.ndarray]:
    n_c = len(imgs)
    out: dict[str, np.ndarray] = {
        "e1": np.full(n_c, np.nan, dtype=np.float64),
        "e2": np.full(n_c, np.nan, dtype=np.float64),
        "s2n": np.full(n_c, np.nan, dtype=np.float64),
        "t_ratio": np.full(n_c, np.nan, dtype=np.float64),
        "det": np.zeros(n_c, dtype=bool),
    }
    if compute_internal_response:
        out["r_gamma"] = np.full(n_c, np.nan, dtype=np.float64)
        out["sel_1p"] = np.zeros(n_c, dtype=bool)
        out["sel_1m"] = np.zeros(n_c, dtype=bool)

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
    types = ["noshear", "1p", "1m", "2p", "2m"] if compute_internal_response else ["noshear"]
    boot = ngmix.metacal.MetacalBootstrapper(
        runner=runner,
        psf_runner=psf_runner,
        rng=rng,
        psf="gauss",
        types=types,
        step=0.01,
        fixnoise=True,
    )

    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        sig = float(sig_sky[i])
        sc = float(px_scale[i])
        wgt = np.full((MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), 1.0 / (sig * sig), dtype=np.float64)
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)

        rng.seed(int(seeds[i]) & 0xFFFFFFFF)
        im = imgs[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        obs = ngmix.Observation(
            image=im,
            weight=wgt,
            jacobian=jac,
            psf=ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac),
        )
        try:
            res, obs_d = boot.go(obs)
            rk = res["noshear"]
            tpsf = float(obs_d["noshear"].psf.meta["result"]["T"])
            if rk["flags"] == 0 and tpsf > 0 and rk["flux"] > 1e-3 and rk["s2n"] > 1.0 and rk["T"] > 0.0:
                out["det"][i] = True
                out["e1"][i] = float(rk["g"][0])
                out["e2"][i] = float(rk["g"][1])
                out["s2n"][i] = float(rk["s2n"])
                out["t_ratio"][i] = float(rk["T"] / tpsf)
            if compute_internal_response:
                if all(res[t]["flags"] == 0 for t in ("1p", "1m", "2p", "2m")):
                    r11 = (float(res["1p"]["g"][0]) - float(res["1m"]["g"][0])) / 0.02
                    r22 = (float(res["2p"]["g"][1]) - float(res["2m"]["g"][1])) / 0.02
                    out["r_gamma"][i] = 0.5 * (r11 + r22)
                for st in ("1p", "1m"):
                    rs = res[st]
                    tpsf_s = float(obs_d[st].psf.meta["result"]["T"])
                    if rs["flags"] == 0 and tpsf_s > 0 and rs["s2n"] > 10.0 and (rs["T"] / tpsf_s) > 0.5:
                        out[f"sel_{st}"][i] = True
        except Exception:
            continue
    return out


def _draw_moffat_psf(fwhm: float, e1: float, e2: float, px_scale: float) -> np.ndarray:
    e_abs = math.hypot(e1, e2)
    if e_abs > 0.15:
        e1 *= 0.15 / e_abs
        e2 *= 0.15 / e_abs
    psf = galsim.Moffat(beta=PSF_BETA_CFIS, fwhm=max(fwhm, 0.30)).shear(g1=e1, g2=e2)
    return psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale).array.astype(np.float32)


def _flux_for_target_snr(
    gal_unit: galsim.GSObject,
    psf_nom: galsim.GSObject,
    target_snr: float,
    sigma_sky_ref: float,
    px_scale: float,
) -> float:
    """Compute physical galaxy flux that yields ``target_snr`` at fiducial UNIONS depth."""
    im = galsim.Convolve(gal_unit, psf_nom).drawImage(nx=33, ny=33, scale=px_scale).array
    norm = math.sqrt(float(np.sum(im * im)))
    return float(target_snr * sigma_sky_ref / max(norm, 1e-8))


def _evaluate_condition_on_tile(
    sky_stamps: np.ndarray,
    sky_masks: np.ndarray,
    sky_scale_factor: float,
    iq_override: float | None,
    tile_info: dict[str, Any],
    gal_specs: list[dict[str, Any]],
    psf_res_tile: dict[str, dict[str, float]],
    reg_dx_px: float,
    reg_dy_px: float,
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Render and measure +g1, -g1, and noshear for both gs_v22 and mcal_psfex
    under a single observing condition on a tile (exact CRN).
    """
    n_obj = len(gal_specs)
    px_scale = float(tile_info["pixel_scale"])
    sig_sky = float(tile_info["sigma_sky_adu"]) * float(sky_scale_factor)
    iq = float(tile_info["iqfinal"]) if iq_override is None else float(iq_override)
    T_nom = float(T_from_moffat_fwhm(iq))

    imgs_ns = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_p = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_m = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    psf_gs = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    psf_mc = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)

    bin_ids = np.empty(n_obj, dtype=np.int32)
    dx_sub = np.empty(n_obj, dtype=np.float64)
    dy_sub = np.empty(n_obj, dtype=np.float64)
    e1_psf_arr = np.empty(n_obj, dtype=np.float64)
    obj_seeds = np.empty(n_obj, dtype=np.uint64)

    cen_nom = (STAMP_SIZE - 1) / 2.0

    for idx, sp in enumerate(gal_specs):
        bin_ids[idx] = sp["bin_id"]
        dx_sub[idx] = sp["ox"]
        dy_sub[idx] = sp["oy"]
        e1_psf_arr[idx] = sp["e1_psf"]
        obj_seeds[idx] = sp["seed"]

        # True chromatic PSF for this galaxy
        dT_true = sp["dT_true"]
        T_true = T_nom * (1.0 + dT_true)
        fwhm_true = float(moffat_fwhm_from_T(T_true))
        psf_true_obj = galsim.Moffat(beta=PSF_BETA_CFIS, fwhm=max(fwhm_true, 0.30)).shear(
            g1=sp["e1_psf"], g2=sp["e2_psf"]
        )

        # Model PSFs:
        # 1) gs_v22: static_res_gp8_eb_cal + Burst 12 2-color chromatic correction
        cg = psf_res_tile["static_res_gp8_eb_cal"]
        T_gs = T_nom * (1.0 + sp["dT_2col"] + sp["z_dT"] * cg["dT_sig"])
        e1_gs = sp["e1_psf"] * (1.0 - cg["shrink"]) + cg["de1_tile"] + sp["z_e1"] * cg["white_e"]
        e2_gs = sp["e2_psf"] * (1.0 - cg["shrink"]) + cg["de2_tile"] + sp["z_e2"] * cg["white_e"]
        psf_gs[idx] = _draw_moffat_psf(float(moffat_fwhm_from_T(T_gs)), e1_gs, e2_gs, px_scale)

        # 2) mcal_psfex: psfex_tuned, uncorrected for chromaticity
        cm = psf_res_tile["psfex_tuned"]
        T_mc = T_nom * (1.0 + sp["z_dT"] * cm["dT_sig"])
        e1_mc = sp["e1_psf"] * (1.0 - cm["shrink"]) + cm["de1_tile"] + sp["z_e1"] * cm["white_e"]
        e2_mc = sp["e2_psf"] * (1.0 - cm["shrink"]) + cm["de2_tile"] + sp["z_e2"] * cm["white_e"]
        psf_mc[idx] = _draw_moffat_psf(float(moffat_fwhm_from_T(T_mc)), e1_mc, e2_mc, px_scale)

        bg = sky_stamps[sp["pair_idx"]] * float(sky_scale_factor)
        bmask = sky_masks[sp["pair_idx"]]

        for arm_g, target_arr in ((0.0, imgs_ns), (+G_TRUE, imgs_p), (-G_TRUE, imgs_m)):
            g_p = sp["gal_prim"].shear(g1=arm_g, g2=0.0) if arm_g != 0.0 else sp["gal_prim"]
            if sp["gal_comp"] is not None:
                g_c = sp["gal_comp"].shear(g1=arm_g, g2=0.0) if arm_g != 0.0 else sp["gal_comp"]
                g_c = g_c.shift(sp["comp_dx"], sp["comp_dy"])
                scene = galsim.Add([g_p, g_c])
            else:
                scene = g_p
            conv = galsim.Convolve(scene, psf_true_obj).shift(sp["ox"] * px_scale, sp["oy"] * px_scale)
            gal_im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale).array
            comb = bg + gal_im.astype(np.float32)
            um = build_uberseg_mask(comb, sig_sky, bmask, (cen_nom + sp["oy"], cen_nom + sp["ox"]))
            if np.any(um):
                nrng = np.random.default_rng(int(sp["seed"]) ^ 0x5A5A5A)
                comb = comb.copy()
                comb[um] = nrng.normal(0.0, sig_sky, size=int(np.sum(um))).astype(np.float32)
            target_arr[idx] = comb

    sig_arr = np.full(n_obj, sig_sky, dtype=np.float64)
    sc_arr = np.full(n_obj, px_scale, dtype=np.float64)

    # --- Measure gs_v22 (Fix A static-galaxy Recipe B registration) ---
    cen_y_gs = cen_nom + dy_sub + reg_dy_px
    cen_x_gs = cen_nom + dx_sub + reg_dx_px
    gs_ns = run_gs_batch(imgs_ns, psf_gs, cen_y_gs, cen_x_gs, sig_arr, sc_arr, obj_seeds)
    gs_p = run_gs_batch(imgs_p, psf_gs, cen_y_gs, cen_x_gs, sig_arr, sc_arr, obj_seeds)
    gs_m = run_gs_batch(imgs_m, psf_gs, cen_y_gs, cen_x_gs, sig_arr, sc_arr, obj_seeds)

    # --- Measure mcal_psfex ---
    mc_ns = run_mcal_batch(imgs_ns, psf_mc, dx_sub, dy_sub, sig_arr, sc_arr, obj_seeds, compute_internal_response=True)
    mc_p = run_mcal_batch(imgs_p, psf_mc, dx_sub, dy_sub, sig_arr, sc_arr, obj_seeds, compute_internal_response=False)
    mc_m = run_mcal_batch(imgs_m, psf_mc, dx_sub, dy_sub, sig_arr, sc_arr, obj_seeds, compute_internal_response=False)

    # Aggregate per-bin sufficient statistics for this tile & condition
    out: dict[str, dict[str, np.ndarray]] = {}

    # 1. gs_v22: use Wave 16 smooth weights (from genshear w & flags == 0)
    gs_stats = {
        "m_bin": np.full(N_TOMO_BINS, np.nan),
        "r_gamma": np.full(N_TOMO_BINS, np.nan),
        "alpha_psf": np.full(N_TOMO_BINS, np.nan),
        "w_sum": np.zeros(N_TOMO_BINS),
        "n_eff": np.zeros(N_TOMO_BINS),
        "num_p": np.zeros(N_TOMO_BINS),
        "den_p": np.zeros(N_TOMO_BINS),
        "num_m": np.zeros(N_TOMO_BINS),
        "den_m": np.zeros(N_TOMO_BINS),
        "alpha_num": np.zeros(N_TOMO_BINS),
        "alpha_den": np.zeros(N_TOMO_BINS),
    }
    for b in range(N_TOMO_BINS):
        mb = bin_ids == b
        ok_ns = mb & (gs_ns["flags"] == 0) & np.isfinite(gs_ns["e1"]) & np.isfinite(gs_ns["R11"]) & (gs_ns["w"] > 0)
        ok_p = mb & (gs_p["flags"] == 0) & np.isfinite(gs_p["e1"]) & np.isfinite(gs_p["R11"]) & (gs_p["w"] > 0)
        ok_m = mb & (gs_m["flags"] == 0) & np.isfinite(gs_m["e1"]) & np.isfinite(gs_m["R11"]) & (gs_m["w"] > 0)

        num_p = float(np.sum(gs_p["w"][ok_p] * gs_p["e1"][ok_p]))
        den_p = float(np.sum(gs_p["R11"][ok_p]))
        num_m = float(np.sum(gs_m["w"][ok_m] * gs_m["e1"][ok_m]))
        den_m = float(np.sum(gs_m["R11"][ok_m]))
        gs_stats["num_p"][b] = num_p
        gs_stats["den_p"][b] = den_p
        gs_stats["num_m"][b] = num_m
        gs_stats["den_m"][b] = den_m

        if den_p > 0 and den_m > 0:
            g1_est = 0.5 * (num_p / den_p - num_m / den_m)
            gs_stats["m_bin"][b] = g1_est / G_TRUE - 1.0

        w_ns = gs_ns["w"][ok_ns]
        if len(w_ns) > 0:
            gs_stats["w_sum"][b] = float(np.sum(w_ns))
            gs_stats["n_eff"][b] = float((np.sum(w_ns) ** 2) / max(np.sum(w_ns ** 2), 1e-18))
            gs_stats["r_gamma"][b] = float(np.sum(gs_ns["R11"][ok_ns]) / np.sum(w_ns))

        # Shape-noise-cancelled alpha_PSF from paired (+g1, -g1) mean shear vs e1_psf
        ok_both = ok_p & ok_m
        if np.sum(ok_both) > 10 and den_p > 0 and den_m > 0:
            r_eff = 0.5 * (den_p / max(float(np.sum(gs_p["w"][ok_p])), 1e-12) + den_m / max(float(np.sum(gs_m["w"][ok_m])), 1e-12))
            e1_zero = 0.5 * (gs_p["e1"][ok_both] + gs_m["e1"][ok_both]) / max(r_eff, 0.05)
            w_b = 0.5 * (gs_p["w"][ok_both] + gs_m["w"][ok_both])
            ep = e1_psf_arr[ok_both]
            ep_c = ep - float(np.sum(w_b * ep) / np.sum(w_b))
            ez_c = e1_zero - float(np.sum(w_b * e1_zero) / np.sum(w_b))
            a_num = float(np.sum(w_b * ep_c * ez_c))
            a_den = float(np.sum(w_b * ep_c * ep_c))
            gs_stats["alpha_num"][b] = a_num
            gs_stats["alpha_den"][b] = a_den
            if a_den > 1e-12:
                gs_stats["alpha_psf"][b] = a_num / a_den
    out["gs_v22"] = gs_stats

    # 2. mcal_psfex: standard UNIONS S/N > 10, T/T_psf > 0.5 selection + R_gamma + R_sel
    mc_stats = {
        "m_bin": np.full(N_TOMO_BINS, np.nan),
        "r_gamma": np.full(N_TOMO_BINS, np.nan),
        "alpha_psf": np.full(N_TOMO_BINS, np.nan),
        "w_sum": np.zeros(N_TOMO_BINS),
        "n_eff": np.zeros(N_TOMO_BINS),
        "num_p": np.zeros(N_TOMO_BINS),
        "den_p": np.zeros(N_TOMO_BINS),
        "num_m": np.zeros(N_TOMO_BINS),
        "den_m": np.zeros(N_TOMO_BINS),
        "alpha_num": np.zeros(N_TOMO_BINS),
        "alpha_den": np.zeros(N_TOMO_BINS),
    }
    for b in range(N_TOMO_BINS):
        mb = bin_ids == b
        sel_ns = mb & mc_ns["det"] & (mc_ns["s2n"] > 10.0) & (mc_ns["t_ratio"] > 0.5)
        sel_p = mb & mc_p["det"] & (mc_p["s2n"] > 10.0) & (mc_p["t_ratio"] > 0.5)
        sel_m = mb & mc_m["det"] & (mc_m["s2n"] > 10.0) & (mc_m["t_ratio"] > 0.5)

        ok_rg = sel_ns & np.isfinite(mc_ns["r_gamma"])
        r_g = float(np.mean(mc_ns["r_gamma"][ok_rg])) if np.sum(ok_rg) > 5 else np.nan
        s1p = mb & mc_ns["sel_1p"] & mc_ns["det"] & np.isfinite(mc_ns["e1"])
        s1m = mb & mc_ns["sel_1m"] & mc_ns["det"] & np.isfinite(mc_ns["e1"])
        r_s = (
            (float(np.mean(mc_ns["e1"][s1p])) - float(np.mean(mc_ns["e1"][s1m]))) / 0.02
            if (np.sum(s1p) > 5 and np.sum(s1m) > 5)
            else 0.0
        )
        r_tot = r_g + r_s if np.isfinite(r_g) else np.nan

        n_p = int(np.sum(sel_p))
        n_m = int(np.sum(sel_m))
        mc_stats["w_sum"][b] = float(np.sum(sel_ns))
        mc_stats["n_eff"][b] = float(np.sum(sel_ns))
        mc_stats["r_gamma"][b] = r_tot

        if n_p > 5 and n_m > 5 and np.isfinite(r_tot) and abs(r_tot) > 0.05:
            num_p = float(np.sum(mc_p["e1"][sel_p]))
            den_p = float(n_p) * r_tot
            num_m = float(np.sum(mc_m["e1"][sel_m]))
            den_m = float(n_m) * r_tot
            mc_stats["num_p"][b] = num_p
            mc_stats["den_p"][b] = den_p
            mc_stats["num_m"][b] = num_m
            mc_stats["den_m"][b] = den_m
            g1_est = 0.5 * (num_p / den_p - num_m / den_m)
            mc_stats["m_bin"][b] = g1_est / G_TRUE - 1.0

        ok_both = sel_p & sel_m
        if np.sum(ok_both) > 10 and np.isfinite(r_tot) and abs(r_tot) > 0.05:
            e1_zero = 0.5 * (mc_p["e1"][ok_both] + mc_m["e1"][ok_both]) / r_tot
            ep = e1_psf_arr[ok_both]
            ep_c = ep - float(np.mean(ep))
            ez_c = e1_zero - float(np.mean(e1_zero))
            a_num = float(np.sum(ep_c * ez_c))
            a_den = float(np.sum(ep_c * ep_c))
            mc_stats["alpha_num"][b] = a_num
            mc_stats["alpha_den"][b] = a_den
            if a_den > 1e-12:
                mc_stats["alpha_psf"][b] = a_num / a_den
    out["mcal_psfex"] = mc_stats

    return out


def _build_tile_galaxy_population(
    tile_info: dict[str, Any],
    pairs_per_bin: int,
    b9: dict[str, np.ndarray],
    b11: dict[str, np.ndarray],
    rng: np.random.Generator,
    sigma_sky_fid: float,
) -> list[dict[str, Any]]:
    """Draw 90-deg CRN galaxy pairs per tomographic bin S1-S4 from Euclid DR1
    morphology and colors (Burst 9 & Burst 11). Physical galaxy fluxes are fixed
    to the fiducial UNIONS depth so that varying tile sky_rms / IQFINAL naturally
    alters S/N, T/T_psf, and selection response exactly as on real sky.
    """
    px_scale = float(tile_info["pixel_scale"])
    psf_fid = galsim.Moffat(beta=PSF_BETA_CFIS, fwhm=0.69)

    gal_specs: list[dict[str, Any]] = []
    pair_counter = 0
    for b_idx, bname in enumerate(TOMO_BINS):
        hlr_pool = b9[f"dr1_{bname}_hlr"]
        n_pool = b9[f"dr1_{bname}_n"]
        e_pool = b9[f"dr1_{bname}_e"]
        snr_pool = b9[f"dr1_{bname}_snr"]
        gr_pool = b11[f"{bname}_dr1_gr"]
        ri_pool = b11[f"{bname}_dr1_ri"]

        p_sep = b9[f"pair_{bname}_all_sep"]
        p_fr = b9[f"pair_{bname}_all_fr"]
        p_hlr2 = b9[f"pair_{bname}_all_hlr2"]
        p_n2 = b9[f"pair_{bname}_all_n2"]
        p_e2 = b9[f"pair_{bname}_all_e2"]

        for _ in range(pairs_per_bin):
            k = int(rng.integers(0, len(hlr_pool)))
            hlr = float(np.clip(hlr_pool[k], 0.12, 1.8))
            sersic_n = float(np.clip(n_pool[k], 0.5, 4.0))
            e_mag = float(np.clip(e_pool[k], 0.0, 0.70))
            snr_target = float(np.clip(snr_pool[k], 11.0, 220.0))
            phi0 = float(rng.uniform(0.0, math.pi))

            ck = int(rng.integers(0, len(gr_pool)))
            gr = float(gr_pool[ck])
            ri = float(ri_pool[ck])
            dT_true = float(chromatic_dT_over_T_true(gr, ri))
            dT_2col = float(chromatic_dT_over_T_2col_correction(gr, ri))

            ox = float(rng.uniform(-0.5, 0.5))
            oy = float(rng.uniform(-0.5, 0.5))

            # Draw PSF ellipticity from real UNIONS distribution (std ~ 0.03)
            e1_psf = float(rng.normal(0.006, 0.030))
            e2_psf = float(rng.normal(0.009, 0.025))
            z_dT = float(rng.normal(0.0, 1.0))
            z_e1 = float(rng.normal(0.0, 1.0))
            z_e2 = float(rng.normal(0.0, 1.0))

            gal_round = galsim.Sersic(n=sersic_n, half_light_radius=hlr)
            flux_p = _flux_for_target_snr(gal_round, psf_fid, snr_target, sigma_sky_fid, px_scale)
            gal_round = gal_round.withFlux(flux_p)

            # Optional Euclid DR1 companion blend
            has_comp = bool(rng.random() < BLEND_FRAC_BY_BIN[b_idx])
            comp_obj = None
            comp_dx = 0.0
            comp_dy = 0.0
            if has_comp and len(p_sep) > 0:
                pk = int(rng.integers(0, len(p_sep)))
                sep = float(np.clip(p_sep[pk], 0.6, 3.5))
                fr = float(np.clip(p_fr[pk], 0.05, 1.5))
                hlr_c = float(np.clip(p_hlr2[pk], 0.12, 1.5))
                n_c = float(np.clip(p_n2[pk], 0.5, 4.0))
                ec = float(np.clip(p_e2[pk], 0.0, 0.65))
                pa_c = float(rng.uniform(0.0, 2.0 * math.pi))
                phi_c = float(rng.uniform(0.0, math.pi))
                comp_obj = (
                    galsim.Sersic(n=n_c, half_light_radius=hlr_c)
                    .shear(g=ec, beta=phi_c * galsim.radians)
                    .withFlux(flux_p * fr)
                )
                comp_dx = sep * math.cos(pa_c)
                comp_dy = sep * math.sin(pa_c)

            for rot_idx in (0, 1):
                phi = phi0 + rot_idx * (math.pi / 2.0)
                gal_p = gal_round.shear(g=e_mag, beta=phi * galsim.radians)
                gal_specs.append(
                    {
                        "bin_id": b_idx,
                        "pair_idx": pair_counter,
                        "ox": ox,
                        "oy": oy,
                        "e1_psf": e1_psf,
                        "e2_psf": e2_psf,
                        "dT_true": dT_true,
                        "dT_2col": dT_2col,
                        "z_dT": z_dT,
                        "z_e1": z_e1,
                        "z_e2": z_e2,
                        "gal_prim": gal_p,
                        "gal_comp": comp_obj,
                        "comp_dx": comp_dx,
                        "comp_dy": comp_dy,
                        "seed": int(rng.integers(1, 2**31 - 1)),
                    }
                )
            pair_counter += 1
    return gal_specs


def worker_process_tile(args: tuple) -> dict[str, Any]:
    """Process one real UNIONS CFIS tile (Arm A real conditions, plus optional Arm B ladders)."""
    (
        tile_idx,
        tile_info,
        pairs_per_bin,
        run_ladders,
        ladder_pairs_per_bin,
        b9_data,
        b11_data,
        sigma_sky_fid,
        seed,
    ) = args
    t0 = time.time()
    rng = np.random.default_rng(seed + 10007 * tile_idx)

    n_pairs_tot = N_TOMO_BINS * pairs_per_bin
    sky_stamps, sky_masks = extract_real_sky_stamps_for_tile(tile_info, n_pairs_tot, seed + 50021 * tile_idx)
    px_scale = float(tile_info["pixel_scale"])

    psf_res_tile: dict[str, dict[str, float]] = {}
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

    reg_dx_px = (float(rng.normal(0.0, W18_FIXA_SCATTER_MAS)) + W18_FIXA_COH_MED_MAS) * 1e-3 / px_scale
    reg_dy_px = (float(rng.normal(0.0, W18_FIXA_SCATTER_MAS))) * 1e-3 / px_scale

    gal_specs = _build_tile_galaxy_population(tile_info, pairs_per_bin, b9_data, b11_data, rng, sigma_sky_fid)

    # Arm A: Real tile observing conditions
    real_res = _evaluate_condition_on_tile(
        sky_stamps,
        sky_masks,
        sky_scale_factor=1.0,
        iq_override=None,
        tile_info=tile_info,
        gal_specs=gal_specs,
        psf_res_tile=psf_res_tile,
        reg_dx_px=reg_dx_px,
        reg_dy_px=reg_dy_px,
        seed=seed + 100 * tile_idx,
    )

    seeing_ladder_res = None
    nexp_ladder_res = None
    if run_ladders:
        # Take first ladder_pairs_per_bin pairs per bin for exact CRN ladders
        sub_specs = []
        counts = [0] * N_TOMO_BINS
        for sp in gal_specs:
            b = sp["bin_id"]
            if counts[b] < 2 * ladder_pairs_per_bin:
                sub_specs.append(sp)
                counts[b] += 1

        # Normalize sky noise to fiducial 4-exp depth for clean ceteris-paribus ladders
        fid_scale = sigma_sky_fid / max(float(tile_info["sigma_sky_adu"]), 1e-6)

        seeing_ladder_res = []
        for iq_val in SEEING_LADDER_ARCSEC:
            seeing_ladder_res.append(
                _evaluate_condition_on_tile(
                    sky_stamps,
                    sky_masks,
                    sky_scale_factor=fid_scale,
                    iq_override=iq_val,
                    tile_info=tile_info,
                    gal_specs=sub_specs,
                    psf_res_tile=psf_res_tile,
                    reg_dx_px=reg_dx_px,
                    reg_dy_px=reg_dy_px,
                    seed=seed + 200 * tile_idx,
                )
            )

        nexp_ladder_res = []
        for nexp_val in NEXP_LADDER:
            # sky_rms scales as 1 / sqrt(n_exp) relative to fiducial n_exp = 4
            sc_nexp = fid_scale * math.sqrt(4.0 / float(nexp_val))
            nexp_ladder_res.append(
                _evaluate_condition_on_tile(
                    sky_stamps,
                    sky_masks,
                    sky_scale_factor=sc_nexp,
                    iq_override=0.69,
                    tile_info=tile_info,
                    gal_specs=sub_specs,
                    psf_res_tile=psf_res_tile,
                    reg_dx_px=reg_dx_px,
                    reg_dy_px=reg_dy_px,
                    seed=seed + 300 * tile_idx,
                )
            )

    dt = time.time() - t0
    log(
        f"Tile {tile_idx:02d} ({tile_info['tile_id']} IQ={tile_info['iqfinal']:.3f}\" "
        f"n_exp={tile_info['n_exp']:.1f} sig={tile_info['sigma_sky_adu']:.2f} "
        f"rho*={tile_info['rho_star']:.1f}) done in {dt:.1f}s (ladders={run_ladders})"
    )
    return {
        "tile_idx": tile_idx,
        "tile_info": tile_info,
        "real": real_res,
        "seeing_ladder": seeing_ladder_res,
        "nexp_ladder": nexp_ladder_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tiles", type=int, default=24)
    parser.add_argument("--pairs-per-bin-tile", type=int, default=120)
    parser.add_argument("--n-ladder-tiles", type=int, default=8)
    parser.add_argument("--ladder-pairs-per-bin", type=int, default=80)
    parser.add_argument("--n-workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    log("Selecting diverse real UNIONS CFIS tiles...")
    tiles = select_diverse_unions_tiles(n_tiles=args.n_tiles)
    sigma_sky_fid = float(np.median([t["sigma_sky_adu"] for t in tiles]))
    log(
        f"Selected {len(tiles)} tiles: IQFINAL [{tiles[0]['iqfinal']:.3f}, {tiles[-1]['iqfinal']:.3f}]\", "
        f"sigma_sky_fid={sigma_sky_fid:.3f} ADU"
    )

    b9 = {k: np.asarray(v) for k, v in np.load(BURST9_NPZ, allow_pickle=True).items()}
    b11 = {k: np.asarray(v) for k, v in np.load(BURST11_NPZ, allow_pickle=True).items()}

    # Choose evenly spaced subset of tiles for the controlled CRN ladders
    ladder_idx_set = set(np.linspace(0, len(tiles) - 1, min(args.n_ladder_tiles, len(tiles)), dtype=int).tolist())

    tasks = [
        (
            i,
            tiles[i],
            args.pairs_per_bin_tile,
            i in ladder_idx_set,
            args.ladder_pairs_per_bin,
            b9,
            b11,
            sigma_sky_fid,
            SEED,
        )
        for i in range(len(tiles))
    ]

    results: list[dict[str, Any]] = []
    if args.n_workers > 1:
        with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
            for r in ex.map(worker_process_tile, tasks):
                results.append(r)
    else:
        for task in tasks:
            results.append(worker_process_tile(task))
    results.sort(key=lambda r: r["tile_idx"])

    # Pack arrays into clean NPZ + JSON
    n_t = len(results)
    tile_iq = np.array([r["tile_info"]["iqfinal"] for r in results], dtype=np.float64)
    tile_nexp = np.array([r["tile_info"]["n_exp"] for r in results], dtype=np.float64)
    tile_sig = np.array([r["tile_info"]["sigma_sky_adu"] for r in results], dtype=np.float64)
    tile_log_sig = np.log(tile_sig / sigma_sky_fid)
    tile_rho = np.array([r["tile_info"]["rho_star"] for r in results], dtype=np.float64)
    tile_ra = np.array([r["tile_info"]["ra"] for r in results], dtype=np.float64)
    tile_dec = np.array([r["tile_info"]["dec"] for r in results], dtype=np.float64)
    tile_ids = np.array([r["tile_info"]["tile_id"] for r in results])

    npz_dict: dict[str, Any] = {
        "tile_ids": tile_ids,
        "tile_ra": tile_ra,
        "tile_dec": tile_dec,
        "tile_iqfinal": tile_iq,
        "tile_n_exp": tile_nexp,
        "tile_sigma_sky_adu": tile_sig,
        "tile_log_sky_rms": tile_log_sig,
        "tile_rho_star": tile_rho,
        "sigma_sky_fid": np.array(sigma_sky_fid),
        "seeing_ladder_arcsec": np.array(SEEING_LADDER_ARCSEC, dtype=np.float64),
        "nexp_ladder": np.array(NEXP_LADDER, dtype=np.float64),
    }

    ladder_results = [r for r in results if r["seeing_ladder"] is not None]
    n_lt = len(ladder_results)
    n_see = len(SEEING_LADDER_ARCSEC)
    n_nex = len(NEXP_LADDER)

    fields = ("m_bin", "r_gamma", "alpha_psf", "w_sum", "n_eff", "num_p", "den_p", "num_m", "den_m", "alpha_num", "alpha_den")
    for method in ("gs_v22", "mcal_psfex"):
        for f in fields:
            npz_dict[f"real_{method}_{f}"] = np.array([r["real"][method][f] for r in results], dtype=np.float64)
            npz_dict[f"seeing_{method}_{f}"] = np.array(
                [[r["seeing_ladder"][a][method][f] for a in range(n_see)] for r in ladder_results],
                dtype=np.float64,
            )
            npz_dict[f"nexp_{method}_{f}"] = np.array(
                [[r["nexp_ladder"][a][method][f] for a in range(n_nex)] for r in ladder_results],
                dtype=np.float64,
            )

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **npz_dict)

    meta_json = {
        "wave": "River 1 Wave 20 Stage 1",
        "blinding": "Euclid DR1-only + PSF stars + observing-condition maps + synthetic Balrog (ZERO real UNIONS shear, ZERO Q1)",
        "n_tiles": n_t,
        "pairs_per_bin_tile": args.pairs_per_bin_tile,
        "n_galaxies_real_tiles": n_t * N_TOMO_BINS * args.pairs_per_bin_tile * 2,
        "n_ladder_tiles": n_lt,
        "ladder_pairs_per_bin": args.ladder_pairs_per_bin,
        "seeing_ladder_arcsec": list(SEEING_LADDER_ARCSEC),
        "nexp_ladder": list(NEXP_LADDER),
        "sigma_sky_fid": sigma_sky_fid,
        "iqfinal_range": [float(np.min(tile_iq)), float(np.max(tile_iq))],
        "n_exp_range": [float(np.min(tile_nexp)), float(np.max(tile_nexp))],
        "rho_star_range": [float(np.min(tile_rho)), float(np.max(tile_rho))],
        "runtime_s": round(time.time() - t0, 1),
        "out_npz": str(OUT_NPZ),
    }
    OUT_JSON.write_text(json.dumps(meta_json, indent=2) + "\n")
    log(f"Saved {OUT_NPZ} and {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
