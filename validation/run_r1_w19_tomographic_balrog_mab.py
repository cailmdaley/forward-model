#!/usr/bin/env python3
"""River 1 Wave 19: 20-Tile Real-Sky Euclid DR1 Tomographic 4x4 Shear-Response
Matrix M_ab Benchmark (Unified UNIONS v2.2+ gs_0.4_smooth vs mcal_0.707 + psfex_tuned).

Runs a redshift-selective 90-deg CRN Balrog campaign across 20 diverse real
UNIONS CFIS MegaCam r-band tiles (Dec ~ 56.5-64.0 deg, IQFINAL ~ 0.58-0.88")
using Euclid DR1 Wide North S1-S4 empirical morphology, colors, and physical-pair
vs chance-projection companion populations (Delta Burst 9 & Burst 11; strictly
Euclid DR1-only, ZERO real UNIONS galaxy shear, ZERO Euclid Q1).

Measures the full 4x4 tomographic response matrix M_ab = d<g_a> / dgamma_b,
diagonal m_a^diag, uniform-shear m_a^unif, off-diagonal cross-bin leakage
M_{a != b}, linearity closure sum_b M_ab == 1 + m_a^unif, and MacCrann+22
effective n_eff(z) / Delta z_blend,a for:
  1. Unified UNIONS v2.2+ gs_0.4_smooth (Fix A static-galaxy Recipe B +
     static_res_gp8_eb_cal + Burst 12 2-color chromatic PSF + Wave 16 smooth weights),
  2. Baseline mcal_0.707 + psfex_tuned (production reference),
  3. Isolated-only control (verifying M_{a != b} = 0 and Delta z_blend = 0).

Uses exact CRN skip optimization: for any object whose primary bin != b and
companion bin != b, the +-gamma_b stamp is bit-for-bit identical to the noshear
arm, cutting compute ~3.5x with zero approximation.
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

from narcissus.observe.unions_tomographic_blending import (
    N_TOMO_BINS,
    PARENT_DENSITY_PER_BIN,
    TOMO_BINS,
    W16_SMOOTH_WEIGHT_PHI_GS,
    W17_PSF_MODELS,
    W18_FIXA_COH_MED_MAS,
    W18_FIXA_SCATTER_MAS,
    apply_selective_shear_to_companion,
    build_companion_bin_probability_matrix,
    build_unions_source_nz,
    chromatic_dT_over_T_2col_correction,
    chromatic_dT_over_T_true,
    compute_effective_nz_and_dz_blend,
    extract_tomographic_response_matrix,
    quadratic_smooth_weight_np,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
BURST11_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w19_tomographic_balrog_mab.json")
OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w19_tomographic_balrog_mab_tiles.npz")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
ZP_CFIS = 30.0
G_TRUE = 0.02
SEED = 2026121819


def log(*args: object) -> None:
    print(f"[r1w19-mab {time.strftime('%H:%M:%S')}]", *args, flush=True)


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
    """Extract n_pairs real UNIONS sky background stamps from a CFIS tile."""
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
            # Reject stamps with huge saturated star core right at center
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


def run_gs_subset(
    imgs: np.ndarray,
    psfs: np.ndarray,
    cen_y: np.ndarray,
    cen_x: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run genshear Moments gs_0.4_smooth on a batch of stamps."""
    n_obj = len(imgs)
    if n_obj == 0:
        return {
            "e1": np.zeros(0, dtype=np.float64),
            "e2": np.zeros(0, dtype=np.float64),
            "w": np.zeros(0, dtype=np.float64),
            "R11": np.zeros(0, dtype=np.float64),
            "R22": np.zeros(0, dtype=np.float64),
            "flags": np.zeros(0, dtype=np.int32),
        }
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


def measure_mcal_subset(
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
    """Run ngmix MetacalBootstrapper (mcal_0.707) on a subset of stamps."""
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
    if n_c == 0:
        return out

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
                ok_r = all(res[t]["flags"] == 0 for t in ("1p", "1m", "2p", "2m"))
                if ok_r:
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


def _render_stamp(
    bg: np.ndarray,
    bmask: np.ndarray,
    sig_sky: float,
    px_scale: float,
    ox: float,
    oy: float,
    gal_prim: galsim.GSObject,
    psf_true: galsim.GSObject,
    comp_spec: dict[str, Any] | None,
    gamma_bins: list[float],
    primary_bin: int,
    noise_seed: int,
) -> tuple[np.ndarray, bool]:
    """Render a single primary (+ optional companion) stamp on real UNIONS sky
    with deterministic noise-replaced uberseg.
    """
    if comp_spec is None:
        geom = apply_selective_shear_to_companion(primary_bin, -1, False, 0.0, 0.0, gamma_bins)
        g_obj = gal_prim.shear(g1=geom.primary_g1, g2=0.0) if geom.primary_g1 != 0.0 else gal_prim
        scene = g_obj
    else:
        geom = apply_selective_shear_to_companion(
            primary_bin=primary_bin,
            comp_bin=comp_spec["comp_bin"],
            is_physical_pair=comp_spec["is_phys"],
            sep_arcsec=comp_spec["sep"],
            pos_angle_rad=comp_spec["pa"],
            gamma_bins=gamma_bins,
        )
        g_p = gal_prim.shear(g1=geom.primary_g1, g2=0.0) if geom.primary_g1 != 0.0 else gal_prim
        g_c = comp_spec["gal_comp"]
        if geom.comp_g1 != 0.0:
            g_c = g_c.shear(g1=geom.comp_g1, g2=0.0)
        g_c = g_c.shift(geom.dx_comp_arcsec, geom.dy_comp_arcsec)
        scene = galsim.Add([g_p, g_c])

    conv = galsim.Convolve(scene, psf_true).shift(ox * px_scale, oy * px_scale)
    gal_im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale).array
    comb = bg + gal_im.astype(np.float32)

    cen_nom = (STAMP_SIZE - 1) / 2.0
    um = build_uberseg_mask(comb, sig_sky, bmask, (cen_nom + oy, cen_nom + ox))
    if np.any(um):
        nrng = np.random.default_rng(noise_seed)
        comb = comb.copy()
        comb[um] = nrng.normal(0.0, sig_sky, size=int(np.sum(um))).astype(np.float32)
    return comb, geom.changed_from_noshear


def process_single_tile(args: tuple) -> dict[str, Any]:
    """Process one real UNIONS CFIS tile end-to-end across all shear arms
    (blended population + isolated-only control) for both v2.2+ gs_0.4_smooth
    and mcal_0.707 + psfex_tuned.
    """
    tile_idx, tile_info, pairs_per_bin, b9_data, b11_data, seed = args
    t0 = time.time()
    rng = np.random.default_rng(seed + 10007 * tile_idx)

    pop_mat = build_companion_bin_probability_matrix()
    n_pairs_tot = N_TOMO_BINS * pairs_per_bin
    n_obj = n_pairs_tot * 2

    sky_stamps, sky_masks = extract_real_sky_stamps_for_tile(tile_info, n_pairs_tot, seed + 50021 * tile_idx)
    sig_sky = float(tile_info["sigma_sky_adu"])
    px_scale = float(tile_info["pixel_scale"])
    iq = float(tile_info["iqfinal"])
    T_nom = T_from_moffat_fwhm(iq)

    # Per-tile PSF residual draws for static_res_gp8_eb_cal (v2.2+ gs) vs psfex_tuned (mcal)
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

    e1_psf_base = float(rng.normal(0.0, 0.020))
    e2_psf_base = float(rng.normal(0.0, 0.020))

    # Fix A static-galaxy Recipe B per-tile registration offset (Wave 18 Stage 1: 1.40 mas RMS + 0.25 mas coh)
    reg_dx_px = (float(rng.normal(0.0, W18_FIXA_SCATTER_MAS)) + W18_FIXA_COH_MED_MAS) * 1e-3 / px_scale
    reg_dy_px = (float(rng.normal(0.0, W18_FIXA_SCATTER_MAS))) * 1e-3 / px_scale

    # Pre-allocate per-object metadata and PSFs
    bin_ids = np.empty(n_obj, dtype=np.int32)
    comp_bins = np.full(n_obj, -1, dtype=np.int32)
    is_phys_arr = np.zeros(n_obj, dtype=bool)
    dx_sub = np.empty(n_obj, dtype=np.float64)
    dy_sub = np.empty(n_obj, dtype=np.float64)
    snr_true = np.empty(n_obj, dtype=np.float64)
    hlr_arr = np.empty(n_obj, dtype=np.float64)
    obj_seeds = np.empty(n_obj, dtype=np.uint64)

    psf_gs_v22 = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    psf_mcal_psfex = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)

    # Render stamps:
    # - ns_blend (all n_obj)
    # - slice_p/m[b] only for objects where changed_from_noshear is True!
    # - unif_p/m only for chance-projection objects (for isolated/phys, unif == slice[primary_bin]!)
    # - iso_ns, iso_1p, iso_1m only for blended objects (for isolated, iso == blend!)
    imgs_ns = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    # Lists of (obj_idx, stamp) for sparse arms
    slice_p_stamps: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(N_TOMO_BINS)]
    slice_m_stamps: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(N_TOMO_BINS)]
    unif_p_extra: list[tuple[int, np.ndarray]] = []
    unif_m_extra: list[tuple[int, np.ndarray]] = []
    iso_ns_extra: list[tuple[int, np.ndarray]] = []
    iso_1p_extra: list[tuple[int, np.ndarray]] = []
    iso_1m_extra: list[tuple[int, np.ndarray]] = []

    pair_cursor = 0
    for b_idx, bname in enumerate(TOMO_BINS):
        hlr_p, n_p, e_p, snr_p = b9_data[bname]["iso"]
        gr_p, ri_p = b11_data[bname]
        phys_pool = b9_data[bname]["phys"]
        proj_pool = b9_data[bname]["proj"]

        pick_m = rng.integers(0, len(hlr_p), size=pairs_per_bin)
        pick_c = rng.integers(0, len(gr_p), size=pairs_per_bin)
        phi_b = rng.uniform(0.0, math.pi, size=pairs_per_bin)

        gr_b = np.clip(gr_p[pick_c], -0.2, 2.5)
        ri_b = np.clip(ri_p[pick_c], -0.2, 1.8)
        dT_true_b = chromatic_dT_over_T_true(gr_b, ri_b, bname, rng=rng)
        dT_corr_b = chromatic_dT_over_T_2col_correction(gr_b, ri_b, bname)

        # Assign companion category per pair using exact Euclid DR1 probabilities
        u_cat = rng.random(pairs_per_bin)
        p_phys_a = float(pop_mat.p_phys[b_idx])
        p_proj_row = pop_mat.p_proj_mat[b_idx]
        proj_cdf = np.cumsum(p_proj_row)

        for p_i in range(pairs_per_bin):
            bg = sky_stamps[pair_cursor]
            bmask = sky_masks[pair_cursor]
            pair_cursor += 1

            ox = float(rng.uniform(-0.5, 0.5))
            oy = float(rng.uniform(-0.5, 0.5))

            # Determine companion type: isolated, same-z physical pair, or cross-bin chance projection
            u = float(u_cat[p_i])
            comp_bin = -1
            is_phys = False
            comp_info: dict[str, float] | None = None

            if u < p_phys_a:
                comp_bin = b_idx
                is_phys = True
                ci = int(rng.integers(0, len(phys_pool["sep"])))
                hlr1 = float(np.clip(phys_pool["hlr1"][ci], 0.05, 2.5))
                n1 = float(np.clip(phys_pool["n1"][ci], 0.5, 4.0))
                e1 = float(np.clip(phys_pool["e1"][ci], 0.0, 0.72))
                snr1 = float(np.clip(phys_pool["snr1"][ci], 8.0, 200.0))
                comp_info = {
                    "hlr2": float(np.clip(phys_pool["hlr2"][ci], 0.05, 2.5)),
                    "n2": float(np.clip(phys_pool["n2"][ci], 0.5, 4.0)),
                    "e2": float(np.clip(phys_pool["e2"][ci], 0.0, 0.72)),
                    "fr": float(np.clip(phys_pool["fr"][ci], 0.05, 1.0)),
                    "sep": float(np.clip(phys_pool["sep"][ci], 0.35, 3.0)),
                    "pa": float(rng.uniform(0.0, 2.0 * math.pi)),
                    "phi2": float(rng.uniform(0.0, math.pi)),
                }
            elif u < p_phys_a + float(proj_cdf[-1]):
                rem = u - p_phys_a
                comp_bin = int(np.searchsorted(proj_cdf, rem, side="right"))
                comp_bin = min(comp_bin, N_TOMO_BINS - 1)
                if comp_bin == b_idx:
                    comp_bin = (b_idx + 1) % N_TOMO_BINS
                is_phys = False
                ci = int(rng.integers(0, len(proj_pool["sep"])))
                hlr1 = float(np.clip(proj_pool["hlr1"][ci], 0.05, 2.5))
                n1 = float(np.clip(proj_pool["n1"][ci], 0.5, 4.0))
                e1 = float(np.clip(proj_pool["e1"][ci], 0.0, 0.72))
                snr1 = float(np.clip(proj_pool["snr1"][ci], 8.0, 200.0))
                comp_info = {
                    "hlr2": float(np.clip(proj_pool["hlr2"][ci], 0.05, 2.5)),
                    "n2": float(np.clip(proj_pool["n2"][ci], 0.5, 4.0)),
                    "e2": float(np.clip(proj_pool["e2"][ci], 0.0, 0.72)),
                    "fr": float(np.clip(proj_pool["fr"][ci], 0.05, 1.0)),
                    "sep": float(np.clip(proj_pool["sep"][ci], 0.35, 3.0)),
                    "pa": float(rng.uniform(0.0, 2.0 * math.pi)),
                    "phi2": float(rng.uniform(0.0, math.pi)),
                }
            else:
                mi = int(pick_m[p_i])
                hlr1 = float(np.clip(hlr_p[mi], 0.05, 2.5))
                n1 = float(np.clip(n_p[mi], 0.5, 4.0))
                e1 = float(np.clip(e_p[mi], 0.0, 0.72))
                snr1 = float(np.clip(snr_p[mi], 8.0, 200.0))

            r_eff_px = math.sqrt((hlr1 / px_scale) ** 2 + (iq / (2.355 * px_scale)) ** 2)
            flux1 = float(snr1 * sig_sky * math.sqrt(4.0 * math.pi) * max(r_eff_px, 1.2))

            # True galaxy PSF (with Burst 12 chromaticity)
            T_true_gal = T_nom * (1.0 + float(dT_true_b[p_i]))
            psf_true = galsim.Moffat(beta=PSF_BETA, fwhm=moffat_fwhm_from_T(T_true_gal)).shear(
                g1=e1_psf_base, g2=e2_psf_base
            )

            # Measurement PSFs:
            # 1) v2.2+ gs: static_res_gp8_eb_cal + Burst 12 2-color chromatic correction
            pr_s = psf_res_tile["static_res_gp8_eb_cal"]
            de1_s = pr_s["de1_tile"] + float(rng.normal(0.0, pr_s["white_e"])) + pr_s["shrink"] * e1_psf_base
            de2_s = pr_s["de2_tile"] + float(rng.normal(0.0, pr_s["white_e"])) + pr_s["shrink"] * e2_psf_base
            dT_err_s = float(rng.normal(0.0, pr_s["dT_sig"] * 0.35))
            T_mod_s = T_nom * (1.0 + float(dT_corr_b[p_i]) + dT_err_s)
            pim_gs = (
                galsim.Moffat(beta=PSF_BETA, fwhm=moffat_fwhm_from_T(max(T_mod_s, 0.05)))
                .shear(g1=float(np.clip(e1_psf_base + de1_s, -0.25, 0.25)), g2=float(np.clip(e2_psf_base + de2_s, -0.25, 0.25)))
                .drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale)
                .array.astype(np.float32)
            )

            # 2) Baseline mcal: psfex_tuned (uncorrected chromatic PSF)
            pr_p = psf_res_tile["psfex_tuned"]
            de1_p = pr_p["de1_tile"] + float(rng.normal(0.0, pr_p["white_e"])) + pr_p["shrink"] * e1_psf_base
            de2_p = pr_p["de2_tile"] + float(rng.normal(0.0, pr_p["white_e"])) + pr_p["shrink"] * e2_psf_base
            dT_err_p = float(rng.normal(0.0, pr_p["dT_sig"] * 0.35))
            T_mod_p = T_nom * (1.0 + dT_err_p)
            pim_mc = (
                galsim.Moffat(beta=PSF_BETA, fwhm=moffat_fwhm_from_T(max(T_mod_p, 0.05)))
                .shear(g1=float(np.clip(e1_psf_base + de1_p, -0.25, 0.25)), g2=float(np.clip(e2_psf_base + de2_p, -0.25, 0.25)))
                .drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale)
                .array.astype(np.float32)
            )

            base_gal1 = galsim.Sersic(n=n1, half_light_radius=hlr1, flux=flux1)
            base_gal2 = None
            if comp_info is not None:
                base_gal2 = galsim.Sersic(
                    n=comp_info["n2"],
                    half_light_radius=comp_info["hlr2"],
                    flux=flux1 * comp_info["fr"],
                )

            # 90-degree CRN pair (rot_idx = 0 and 1)
            for rot_idx in range(2):
                obj_i = (b_idx * pairs_per_bin + p_i) * 2 + rot_idx
                ang1 = float(phi_b[p_i] + rot_idx * 0.5 * math.pi)
                gal1_rot = base_gal1.shear(
                    g1=float(e1 * math.cos(2.0 * ang1)),
                    g2=float(e1 * math.sin(2.0 * ang1)),
                )

                comp_spec_rot: dict[str, Any] | None = None
                if comp_info is not None and base_gal2 is not None:
                    # Also rotate companion orientation & PA by 90 deg for exact CRN cancellation!
                    ang2 = float(comp_info["phi2"] + rot_idx * 0.5 * math.pi)
                    gal2_rot = base_gal2.shear(
                        g1=float(comp_info["e2"] * math.cos(2.0 * ang2)),
                        g2=float(comp_info["e2"] * math.sin(2.0 * ang2)),
                    )
                    comp_spec_rot = {
                        "comp_bin": comp_bin,
                        "is_phys": is_phys,
                        "sep": comp_info["sep"],
                        "pa": float(comp_info["pa"] + rot_idx * 0.5 * math.pi),
                        "gal_comp": gal2_rot,
                    }

                bin_ids[obj_i] = b_idx
                comp_bins[obj_i] = comp_bin
                is_phys_arr[obj_i] = is_phys
                dx_sub[obj_i] = ox
                dy_sub[obj_i] = oy
                snr_true[obj_i] = snr1
                hlr_arr[obj_i] = hlr1
                obj_seeds[obj_i] = np.uint64(seed + 1_000_003 * tile_idx + obj_i)
                psf_gs_v22[obj_i] = pim_gs
                psf_mcal_psfex[obj_i] = pim_mc
                n_seed = int(obj_seeds[obj_i] ^ np.uint64(0x9E3779B9)) & 0x7FFFFFFF

                # 1. Noshear arm (blended population)
                im_ns, _ = _render_stamp(
                    bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                    comp_spec_rot, [0.0, 0.0, 0.0, 0.0], b_idx, n_seed,
                )
                imgs_ns[obj_i] = im_ns

                # 2. Slice arms (+-G_TRUE on each slice b that affects this object)
                affected_slices = {b_idx}
                if comp_bin >= 0:
                    affected_slices.add(comp_bin)
                for sb in sorted(affected_slices):
                    gp_vec = [0.0, 0.0, 0.0, 0.0]
                    gm_vec = [0.0, 0.0, 0.0, 0.0]
                    gp_vec[sb] = +G_TRUE
                    gm_vec[sb] = -G_TRUE
                    im_sp, _ = _render_stamp(
                        bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                        comp_spec_rot, gp_vec, b_idx, n_seed,
                    )
                    im_sm, _ = _render_stamp(
                        bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                        comp_spec_rot, gm_vec, b_idx, n_seed,
                    )
                    slice_p_stamps[sb].append((obj_i, im_sp))
                    slice_m_stamps[sb].append((obj_i, im_sm))

                # 3. Uniform-shear arm: differs from slice[b_idx] ONLY when comp_bin >= 0 and comp_bin != b_idx
                if comp_bin >= 0 and comp_bin != b_idx:
                    im_up, _ = _render_stamp(
                        bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                        comp_spec_rot, [+G_TRUE] * 4, b_idx, n_seed,
                    )
                    im_um, _ = _render_stamp(
                        bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                        comp_spec_rot, [-G_TRUE] * 4, b_idx, n_seed,
                    )
                    unif_p_extra.append((obj_i, im_up))
                    unif_m_extra.append((obj_i, im_um))

                # 4. Isolated-only control: differs from blend ONLY when comp_bin >= 0
                if comp_bin >= 0:
                    im_i0, _ = _render_stamp(
                        bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                        None, [0.0] * 4, b_idx, n_seed,
                    )
                    g_own_p = [0.0] * 4
                    g_own_m = [0.0] * 4
                    g_own_p[b_idx] = +G_TRUE
                    g_own_m[b_idx] = -G_TRUE
                    im_ip, _ = _render_stamp(
                        bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                        None, g_own_p, b_idx, n_seed,
                    )
                    im_im, _ = _render_stamp(
                        bg, bmask, sig_sky, px_scale, ox, oy, gal1_rot, psf_true,
                        None, g_own_m, b_idx, n_seed,
                    )
                    iso_ns_extra.append((obj_i, im_i0))
                    iso_1p_extra.append((obj_i, im_ip))
                    iso_1m_extra.append((obj_i, im_im))

    # --- Measurement Stage ---
    sig_arr = np.full(n_obj, sig_sky, dtype=np.float64)
    sc_arr = np.full(n_obj, px_scale, dtype=np.float64)
    cen_nom = (STAMP_SIZE - 1) / 2.0
    cen_x_gs = cen_nom + dx_sub + reg_dx_px
    cen_y_gs = cen_nom + dy_sub + reg_dy_px

    # Wave 16 smooth weights proxy (exact same convention as Wave 18)
    t_ratio_proxy = np.clip((2.0 * hlr_arr * hlr_arr) / max(T_nom, 0.05), 0.1, 20.0)
    w_smooth_obj = quadratic_smooth_weight_np(snr_true, t_ratio_proxy, W16_SMOOTH_WEIGHT_PHI_GS)

    def _measure_both_on_subset(
        idx_arr: np.ndarray,
        im_arr: np.ndarray,
        compute_mcal_resp: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        gs_r = run_gs_subset(
            im_arr, psf_gs_v22[idx_arr], cen_y_gs[idx_arr], cen_x_gs[idx_arr],
            sig_arr[idx_arr], sc_arr[idx_arr], obj_seeds[idx_arr],
        )
        mc_r = measure_mcal_subset(
            im_arr, psf_mcal_psfex[idx_arr], dx_sub[idx_arr], dy_sub[idx_arr],
            sig_arr[idx_arr], sc_arr[idx_arr], obj_seeds[idx_arr],
            compute_internal_response=compute_mcal_resp,
        )
        return gs_r, mc_r

    all_idx = np.arange(n_obj, dtype=np.int64)
    gs_ns, mc_ns = _measure_both_on_subset(all_idx, imgs_ns, compute_mcal_resp=True)

    # Helper to apply sparse arm updates on top of noshear baseline
    def _unpack_and_measure(pairs_list: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        if not pairs_list:
            e = np.zeros(0, dtype=np.int64)
            gs_e, mc_e = _measure_both_on_subset(e, np.zeros((0, STAMP_SIZE, STAMP_SIZE), dtype=np.float32))
            return e, gs_e, mc_e
        idx_a = np.array([p[0] for p in pairs_list], dtype=np.int64)
        im_a = np.stack([p[1] for p in pairs_list], axis=0)
        gs_a, mc_a = _measure_both_on_subset(idx_a, im_a, compute_mcal_resp=False)
        return idx_a, gs_a, mc_a

    # Measure all slice +- arms
    gs_sp: list[dict[str, np.ndarray]] = []
    gs_sm: list[dict[str, np.ndarray]] = []
    mc_sp: list[dict[str, np.ndarray]] = []
    mc_sm: list[dict[str, np.ndarray]] = []

    for sb in range(N_TOMO_BINS):
        idx_p, g_p, m_p = _unpack_and_measure(slice_p_stamps[sb])
        idx_m, g_m, m_m = _unpack_and_measure(slice_m_stamps[sb])

        gp_full = {k: v.copy() for k, v in gs_ns.items()}
        gm_full = {k: v.copy() for k, v in gs_ns.items()}
        mp_full = {k: v.copy() for k, v in mc_ns.items() if k in ("e1", "e2", "s2n", "t_ratio", "det")}
        mm_full = {k: v.copy() for k, v in mc_ns.items() if k in ("e1", "e2", "s2n", "t_ratio", "det")}

        for k in gp_full:
            gp_full[k][idx_p] = g_p[k]
            gm_full[k][idx_m] = g_m[k]
        for k in mp_full:
            mp_full[k][idx_p] = m_p[k]
            mm_full[k][idx_m] = m_m[k]

        gs_sp.append(gp_full)
        gs_sm.append(gm_full)
        mc_sp.append(mp_full)
        mc_sm.append(mm_full)

    # Uniform-shear arm: start from own-bin slice, overwrite chance-projection objects
    idx_up, g_up, m_up = _unpack_and_measure(unif_p_extra)
    idx_um, g_um, m_um = _unpack_and_measure(unif_m_extra)

    gs_unif_p = {k: np.empty_like(v) for k, v in gs_ns.items()}
    gs_unif_m = {k: np.empty_like(v) for k, v in gs_ns.items()}
    mc_unif_p = {k: np.empty_like(mc_ns[k]) for k in ("e1", "e2", "s2n", "t_ratio", "det")}
    mc_unif_m = {k: np.empty_like(mc_ns[k]) for k in ("e1", "e2", "s2n", "t_ratio", "det")}
    for a in range(N_TOMO_BINS):
        ma = bin_ids == a
        for k in gs_unif_p:
            gs_unif_p[k][ma] = gs_sp[a][k][ma]
            gs_unif_m[k][ma] = gs_sm[a][k][ma]
        for k in mc_unif_p:
            mc_unif_p[k][ma] = mc_sp[a][k][ma]
            mc_unif_m[k][ma] = mc_sm[a][k][ma]
    if len(idx_up) > 0:
        for k in gs_unif_p:
            gs_unif_p[k][idx_up] = g_up[k]
            gs_unif_m[k][idx_um] = g_um[k]
        for k in mc_unif_p:
            mc_unif_p[k][idx_up] = m_up[k]
            mc_unif_m[k][idx_um] = m_um[k]

    # Isolated-only control: start from ns/own-bin, overwrite blended objects
    idx_i0, g_i0, m_i0 = _unpack_and_measure(iso_ns_extra)
    # Also compute internal mcal response on iso_ns_extra
    if len(iso_ns_extra) > 0:
        im_i0_arr = np.stack([p[1] for p in iso_ns_extra], axis=0)
        m_i0_resp = measure_mcal_subset(
            im_i0_arr, psf_mcal_psfex[idx_i0], dx_sub[idx_i0], dy_sub[idx_i0],
            sig_arr[idx_i0], sc_arr[idx_i0], obj_seeds[idx_i0],
            compute_internal_response=True,
        )
    else:
        m_i0_resp = None
    idx_ip, g_ip, m_ip = _unpack_and_measure(iso_1p_extra)
    idx_im, g_im, m_im = _unpack_and_measure(iso_1m_extra)

    gs_iso_ns = {k: v.copy() for k, v in gs_ns.items()}
    gs_iso_1p = {k: v.copy() for k, v in gs_unif_p.items()}
    gs_iso_1m = {k: v.copy() for k, v in gs_unif_m.items()}
    mc_iso_ns = {k: v.copy() for k, v in mc_ns.items()}
    mc_iso_1p = {k: v.copy() for k, v in mc_unif_p.items()}
    mc_iso_1m = {k: v.copy() for k, v in mc_unif_m.items()}

    if len(idx_i0) > 0:
        for k in gs_iso_ns:
            gs_iso_ns[k][idx_i0] = g_i0[k]
            gs_iso_1p[k][idx_ip] = g_ip[k]
            gs_iso_1m[k][idx_im] = g_im[k]
        for k in mc_iso_ns:
            if m_i0_resp is not None and k in m_i0_resp:
                mc_iso_ns[k][idx_i0] = m_i0_resp[k]
        for k in mc_iso_1p:
            mc_iso_1p[k][idx_ip] = m_ip[k]
            mc_iso_1m[k][idx_im] = m_im[k]

    # --- Aggregate Per-Tile Weighted Sums for M_ab Extraction ---
    def _agg_gs(ns_d, sp_list, sm_list, up_d, um_d) -> dict[str, Any]:
        # genshear est.Rw already includes est.w (Rw = d(w*e)/dg), so per-object
        # unweighted response is R_gamma = 0.5*(Rw11 + Rw22) / w (exact Wave 18 convention).
        ok_ns = (
            (ns_d["flags"] == 0)
            & np.isfinite(ns_d["e1"])
            & (ns_d["w"] > 0.0)
            & np.isfinite(ns_d["R11"])
            & np.isfinite(ns_d["R22"])
        )
        w_ns = np.where(ok_ns, ns_d["w"] * w_smooth_obj, 0.0)
        r_gamma_ns = np.where(
            ok_ns,
            0.5 * (ns_d["R11"] + ns_d["R22"]) / np.maximum(ns_d["w"], 1e-6),
            0.0,
        )

        slice_num_p = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        slice_den_p = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        slice_num_m = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        slice_den_m = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        unif_num_p = np.zeros(N_TOMO_BINS, dtype=np.float64)
        unif_den_p = np.zeros(N_TOMO_BINS, dtype=np.float64)
        unif_num_m = np.zeros(N_TOMO_BINS, dtype=np.float64)
        unif_den_m = np.zeros(N_TOMO_BINS, dtype=np.float64)
        n_eff_num = np.zeros(N_TOMO_BINS, dtype=np.float64)
        n_eff_den = np.zeros(N_TOMO_BINS, dtype=np.float64)
        sig_e_num = np.zeros(N_TOMO_BINS, dtype=np.float64)
        r_tot_bin = np.zeros(N_TOMO_BINS, dtype=np.float64)

        for a in range(N_TOMO_BINS):
            ma = bin_ids == a
            den_a = float(np.sum(w_ns[ma] * r_gamma_ns[ma]))
            w_sum_a = float(np.sum(w_ns[ma]))
            w2_sum_a = float(np.sum(w_ns[ma] ** 2))
            n_eff_num[a] = w_sum_a
            n_eff_den[a] = w2_sum_a
            r_tot_bin[a] = den_a / max(w_sum_a, 1e-18)
            sig_e_num[a] = float(np.sum(w_ns[ma] * 0.5 * (ns_d["e1"][ma] ** 2 + ns_d["e2"][ma] ** 2)))

            for b in range(N_TOMO_BINS):
                dp = sp_list[b]
                dm = sm_list[b]
                okp = ma & (dp["flags"] == 0) & np.isfinite(dp["e1"]) & (dp["w"] > 0.0)
                okm = ma & (dm["flags"] == 0) & np.isfinite(dm["e1"]) & (dm["w"] > 0.0)
                wp = np.where(okp, dp["w"] * w_smooth_obj, 0.0)
                wm = np.where(okm, dm["w"] * w_smooth_obj, 0.0)
                # Normalize by fixed bin response R_tot_a * sum(w_arm) so weight changes enter cleanly
                slice_num_p[a, b] = float(np.sum(wp * np.nan_to_num(dp["e1"])))
                slice_den_p[a, b] = float(np.sum(wp)) * r_tot_bin[a]
                slice_num_m[a, b] = float(np.sum(wm * np.nan_to_num(dm["e1"])))
                slice_den_m[a, b] = float(np.sum(wm)) * r_tot_bin[a]

            okup = ma & (up_d["flags"] == 0) & np.isfinite(up_d["e1"]) & (up_d["w"] > 0.0)
            okum = ma & (um_d["flags"] == 0) & np.isfinite(um_d["e1"]) & (um_d["w"] > 0.0)
            wup = np.where(okup, up_d["w"] * w_smooth_obj, 0.0)
            wum = np.where(okum, um_d["w"] * w_smooth_obj, 0.0)
            unif_num_p[a] = float(np.sum(wup * np.nan_to_num(up_d["e1"])))
            unif_den_p[a] = float(np.sum(wup)) * r_tot_bin[a]
            unif_num_m[a] = float(np.sum(wum * np.nan_to_num(um_d["e1"])))
            unif_den_m[a] = float(np.sum(wum)) * r_tot_bin[a]

        return {
            "slice_num_p": slice_num_p, "slice_den_p": slice_den_p,
            "slice_num_m": slice_num_m, "slice_den_m": slice_den_m,
            "unif_num_p": unif_num_p, "unif_den_p": unif_den_p,
            "unif_num_m": unif_num_m, "unif_den_m": unif_den_m,
            "w_sum": n_eff_num, "w2_sum": n_eff_den, "r_tot": r_tot_bin, "e2_wsum": sig_e_num,
        }

    def _agg_mcal(ns_d, sp_list, sm_list, up_d, um_d) -> dict[str, Any]:
        def _sel(d):
            return d["det"] & (d["s2n"] > 10.0) & (d["t_ratio"] > 0.5) & np.isfinite(d["e1"]) & np.isfinite(d["e2"])

        ok_ns = _sel(ns_d) & np.isfinite(ns_d["r_gamma"])

        slice_num_p = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        slice_den_p = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        slice_num_m = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        slice_den_m = np.zeros((N_TOMO_BINS, N_TOMO_BINS), dtype=np.float64)
        unif_num_p = np.zeros(N_TOMO_BINS, dtype=np.float64)
        unif_den_p = np.zeros(N_TOMO_BINS, dtype=np.float64)
        unif_num_m = np.zeros(N_TOMO_BINS, dtype=np.float64)
        unif_den_m = np.zeros(N_TOMO_BINS, dtype=np.float64)
        w_sum = np.zeros(N_TOMO_BINS, dtype=np.float64)
        r_tot_bin = np.zeros(N_TOMO_BINS, dtype=np.float64)
        e2_wsum = np.zeros(N_TOMO_BINS, dtype=np.float64)

        for a in range(N_TOMO_BINS):
            ma = bin_ids == a
            sel_a = ma & ok_ns
            n_sel = int(np.sum(sel_a))
            r_g = float(np.mean(ns_d["r_gamma"][sel_a])) if n_sel > 0 else 0.75
            # Internal metacal selection response R_sel = (<e1_ns>_{sel_1p} - <e1_ns>_{sel_1m}) / 0.02
            s1p = ma & ns_d["sel_1p"] & np.isfinite(ns_d["e1"])
            s1m = ma & ns_d["sel_1m"] & np.isfinite(ns_d["e1"])
            if np.any(s1p) and np.any(s1m):
                r_s = (float(np.mean(ns_d["e1"][s1p])) - float(np.mean(ns_d["e1"][s1m]))) / 0.02
            else:
                r_s = 0.0
            r_tot = r_g + r_s
            w_sum[a] = float(n_sel)
            r_tot_bin[a] = r_tot
            e2_wsum[a] = float(np.sum(0.5 * (ns_d["e1"][sel_a] ** 2 + ns_d["e2"][sel_a] ** 2)))

            for b in range(N_TOMO_BINS):
                okp = ma & _sel(sp_list[b])
                okm = ma & _sel(sm_list[b])
                slice_num_p[a, b] = float(np.sum(sp_list[b]["e1"][okp]))
                slice_den_p[a, b] = float(np.sum(okp)) * r_tot
                slice_num_m[a, b] = float(np.sum(sm_list[b]["e1"][okm]))
                slice_den_m[a, b] = float(np.sum(okm)) * r_tot

            okup = ma & _sel(up_d)
            okum = ma & _sel(um_d)
            unif_num_p[a] = float(np.sum(up_d["e1"][okup]))
            unif_den_p[a] = float(np.sum(okup)) * r_tot
            unif_num_m[a] = float(np.sum(um_d["e1"][okum]))
            unif_den_m[a] = float(np.sum(okum)) * r_tot

        return {
            "slice_num_p": slice_num_p, "slice_den_p": slice_den_p,
            "slice_num_m": slice_num_m, "slice_den_m": slice_den_m,
            "unif_num_p": unif_num_p, "unif_den_p": unif_den_p,
            "unif_num_m": unif_num_m, "unif_den_m": unif_den_m,
            "w_sum": w_sum, "w2_sum": w_sum, "r_tot": r_tot_bin, "e2_wsum": e2_wsum,
        }

    # For isolated-only control, off-diagonal slice arms equal iso_ns identically (zero companions)
    gs_iso_sp = [gs_iso_ns for _ in range(N_TOMO_BINS)]
    gs_iso_sm = [gs_iso_ns for _ in range(N_TOMO_BINS)]
    mc_iso_sp = [mc_iso_ns for _ in range(N_TOMO_BINS)]
    mc_iso_sm = [mc_iso_ns for _ in range(N_TOMO_BINS)]
    # Build per-slice isolated dicts where slice b shears only bin b
    gs_iso_sp_list, gs_iso_sm_list = [], []
    mc_iso_sp_list, mc_iso_sm_list = [], []
    for sb in range(N_TOMO_BINS):
        mb = bin_ids == sb
        gp = {k: np.where(mb, gs_iso_1p[k], gs_iso_ns[k]) for k in gs_iso_ns}
        gm = {k: np.where(mb, gs_iso_1m[k], gs_iso_ns[k]) for k in gs_iso_ns}
        mp = {k: np.where(mb, mc_iso_1p[k], mc_iso_ns[k]) for k in mc_iso_1p}
        mm = {k: np.where(mb, mc_iso_1m[k], mc_iso_ns[k]) for k in mc_iso_1m}
        gs_iso_sp_list.append(gp)
        gs_iso_sm_list.append(gm)
        mc_iso_sp_list.append(mp)
        mc_iso_sm_list.append(mm)

    res_tile = {
        "tile_idx": tile_idx,
        "tile_id": tile_info["tile_id"],
        "iqfinal": iq,
        "dec": float(tile_info["dec"]),
        "n_obj": n_obj,
        "n_phys": int(np.sum(is_phys_arr)),
        "n_proj": int(np.sum((comp_bins >= 0) & (~is_phys_arr))),
        "elapsed_sec": time.time() - t0,
        "gs_v22": _agg_gs(gs_ns, gs_sp, gs_sm, gs_unif_p, gs_unif_m),
        "mcal_psfex": _agg_mcal(mc_ns, mc_sp, mc_sm, mc_unif_p, mc_unif_m),
        "gs_v22_iso": _agg_gs(gs_iso_ns, gs_iso_sp_list, gs_iso_sm_list, gs_iso_1p, gs_iso_1m),
        "mcal_psfex_iso": _agg_mcal(mc_iso_ns, mc_iso_sp_list, mc_iso_sm_list, mc_iso_1p, mc_iso_1m),
    }
    return res_tile


def load_dr1_empirical_pools() -> tuple[dict[str, Any], dict[str, Any]]:
    b9_raw = np.load(BURST9_NPZ, allow_pickle=True)
    b11_raw = np.load(BURST11_NPZ, allow_pickle=True)
    b9_data: dict[str, Any] = {}
    b11_data: dict[str, Any] = {}
    for b in TOMO_BINS:
        b9_data[b] = {
            "iso": (
                np.asarray(b9_raw[f"dr1_{b}_hlr"], dtype=np.float64),
                np.asarray(b9_raw[f"dr1_{b}_n"], dtype=np.float64),
                np.asarray(b9_raw[f"dr1_{b}_e"], dtype=np.float64),
                np.asarray(b9_raw[f"dr1_{b}_snr"], dtype=np.float64),
            ),
            "phys": {
                k: np.asarray(b9_raw[f"pair_{b}_phys_{k}"], dtype=np.float64)
                for k in ("hlr1", "n1", "e1", "snr1", "hlr2", "n2", "e2", "fr", "sep")
            },
            "proj": {
                k: np.asarray(b9_raw[f"pair_{b}_proj_{k}"], dtype=np.float64)
                for k in ("hlr1", "n1", "e1", "snr1", "hlr2", "n2", "e2", "fr", "sep")
            },
        }
        b11_data[b] = (
            np.asarray(b11_raw[f"{b}_dr1_gr"], dtype=np.float64),
            np.asarray(b11_raw[f"{b}_dr1_ri"], dtype=np.float64),
        )
    return b9_data, b11_data


def _serialize_method_summary(
    tile_results: list[dict[str, Any]],
    key: str,
    z_grid: np.ndarray,
    nz_base: np.ndarray,
    pairs_per_bin: int,
) -> dict[str, Any]:
    def _stack(field: str) -> np.ndarray:
        return np.stack([tr[key][field] for tr in tile_results], axis=0)

    mab_res = extract_tomographic_response_matrix(
        _stack("slice_num_p"), _stack("slice_den_p"),
        _stack("slice_num_m"), _stack("slice_den_m"),
        _stack("unif_num_p"), _stack("unif_den_p"),
        _stack("unif_num_m"), _stack("unif_den_m"),
        g_step=G_TRUE,
    )
    eff = compute_effective_nz_and_dz_blend(
        mab_res["M_ab"], z_grid, nz_base, M_ab_jk=mab_res["M_ab_jk"]
    )

    # Effective number density & shape noise per bin across all tiles
    n_parent_tot = len(tile_results) * pairs_per_bin * 2
    w_sum = np.sum(_stack("w_sum"), axis=0)
    w2_sum = np.sum(_stack("w2_sum"), axis=0)
    e2_wsum = np.sum(_stack("e2_wsum"), axis=0)
    r_tot = np.sum(_stack("w_sum") * _stack("r_tot"), axis=0) / np.maximum(w_sum, 1e-18)
    n_eff_frac = (w_sum**2) / np.maximum(w2_sum * n_parent_tot, 1e-18)
    n_eff_arcmin2 = n_eff_frac * np.asarray(PARENT_DENSITY_PER_BIN, dtype=np.float64)
    sigma_e = np.sqrt(np.maximum(e2_wsum / np.maximum(w_sum, 1e-18), 1e-6))

    return {
        "M_ab": mab_res["M_ab"].tolist(),
        "M_ab_err": mab_res["M_ab_err"].tolist(),
        "M_ab_cov": mab_res["M_ab_cov"].tolist(),
        "m_diag": mab_res["m_diag"].tolist(),
        "m_diag_err": mab_res["m_diag_err"].tolist(),
        "m_unif_from_M": mab_res["m_unif_from_M"].tolist(),
        "m_unif_from_M_err": mab_res["m_unif_from_M_err"].tolist(),
        "m_unif_direct": mab_res["m_unif_direct"].tolist(),
        "m_unif_direct_err": mab_res["m_unif_direct_err"].tolist(),
        "linearity_residual": mab_res["linearity_residual"].tolist(),
        "linearity_residual_err": mab_res["linearity_residual_err"].tolist(),
        "linearity_zscore": mab_res["linearity_zscore"].tolist(),
        "passes_linearity_2sigma": mab_res["passes_linearity_2sigma"],
        "offdiag_sum": mab_res["offdiag_sum"].tolist(),
        "offdiag_sum_err": mab_res["offdiag_sum_err"].tolist(),
        "offdiag_l1": mab_res["offdiag_l1"].tolist(),
        "offdiag_frob": mab_res["offdiag_frob"],
        "offdiag_frob_err": mab_res["offdiag_frob_err"],
        "z_mean_base": eff["z_mean_base"].tolist(),
        "z_mean_eff": eff["z_mean_eff"].tolist(),
        "dz_blend": eff["dz_blend"].tolist(),
        "dz_blend_err": eff["dz_blend_err"].tolist(),
        "dz_blend_cov": eff["dz_blend_cov"].tolist(),
        "dsigma_z_blend": eff["dsigma_z_blend"].tolist(),
        "n_eff_arcmin2": n_eff_arcmin2.tolist(),
        "sigma_e": sigma_e.tolist(),
        "R_total": r_tot.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tiles", type=int, default=20)
    parser.add_argument("--pairs-per-bin-tile", type=int, default=125)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-npz", type=Path, default=OUT_NPZ)
    args = parser.parse_args()

    t_start = time.time()
    log(f"Starting River 1 Wave 19: n_tiles={args.n_tiles}, pairs_per_bin_tile={args.pairs_per_bin_tile}, workers={args.n_workers}")

    tiles = select_diverse_unions_tiles(args.n_tiles)
    iqs = [t["iqfinal"] for t in tiles]
    decs = [t["dec"] for t in tiles]
    log(f"Selected {len(tiles)} real UNIONS CFIS tiles: Dec={min(decs):.2f}-{max(decs):.2f} deg, IQFINAL={min(iqs):.3f}-{max(iqs):.3f}\"")

    b9_data, b11_data = load_dr1_empirical_pools()
    tasks = [(i, tiles[i], args.pairs_per_bin_tile, b9_data, b11_data, SEED) for i in range(len(tiles))]

    tile_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.n_workers, len(tiles))) as ex:
        for res in ex.map(process_single_tile, tasks):
            log(
                f"  tile {res['tile_idx']:02d}/{len(tiles)} ({res['tile_id']}, IQ={res['iqfinal']:.3f}\") "
                f"n_obj={res['n_obj']} (phys={res['n_phys']}, proj={res['n_proj']}) in {res['elapsed_sec']:.1f}s"
            )
            tile_results.append(res)

    tile_results.sort(key=lambda d: d["tile_idx"])
    z_grid, nz_base = build_unions_source_nz()

    methods = {}
    for k in ("gs_v22", "mcal_psfex", "gs_v22_iso", "mcal_psfex_iso"):
        methods[k] = _serialize_method_summary(tile_results, k, z_grid, nz_base, args.pairs_per_bin_tile)
        m = methods[k]
        log(
            f"Summary [{k}]: m_diag={[round(x*100, 3) for x in m['m_diag']]}%, "
            f"m_unif={[round(x*100, 3) for x in m['m_unif_from_M']]}%, "
            f"offdiag_frob={m['offdiag_frob']:.5f}+-{m['offdiag_frob_err']:.5f}, "
            f"dz_blend={[round(x, 5) for x in m['dz_blend']]}, "
            f"lin_pass={m['passes_linearity_2sigma']}"
        )

    summary = {
        "metadata": {
            "wave": "River 1 Wave 19",
            "blinding": "STRICTLY Euclid DR1-only morphology/pairs + PSF stars + synthetic/injected Balrog on real UNIONS empty skies (ZERO real UNIONS galaxy shear, ZERO Euclid Q1)",
            "n_tiles": len(tiles),
            "pairs_per_bin_tile": args.pairs_per_bin_tile,
            "n_galaxies_per_bin": len(tiles) * args.pairs_per_bin_tile * 2,
            "n_galaxies_total": len(tiles) * args.pairs_per_bin_tile * 2 * N_TOMO_BINS,
            "n_phys_total": int(sum(tr["n_phys"] for tr in tile_results)),
            "n_proj_total": int(sum(tr["n_proj"] for tr in tile_results)),
            "dec_range_deg": [float(min(decs)), float(max(decs))],
            "iqfinal_range_arcsec": [float(min(iqs)), float(max(iqs))],
            "tiles": [{"tile_id": t["tile_id"], "dec": t["dec"], "iqfinal": t["iqfinal"]} for t in tiles],
            "runtime_sec": float(time.time() - t_start),
        },
        "methods": methods,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    log(f"Wrote {args.out_json}")

    # Save tile-level arrays for downstream cosmology/plotting reproducibility
    npz_dict: dict[str, Any] = {"z_grid": z_grid, "nz_base": nz_base}
    for k in ("gs_v22", "mcal_psfex", "gs_v22_iso", "mcal_psfex_iso"):
        for field in ("slice_num_p", "slice_den_p", "slice_num_m", "slice_den_m", "unif_num_p", "unif_den_p", "unif_num_m", "unif_den_m"):
            npz_dict[f"{k}_{field}"] = np.stack([tr[k][field] for tr in tile_results], axis=0)
    np.savez_compressed(args.out_npz, **npz_dict)
    log(f"Wrote {args.out_npz} (total elapsed {time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
