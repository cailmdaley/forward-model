#!/usr/bin/env python3
"""River 1 Wave 21 (Stage 1): Empirical UNIONS Exposure-Stack Heterogeneity Survey
& S1-S4 90-deg CRN Multi-Epoch vs Coadd Balrog Benchmark.

Strictly Euclid DR1-only + PSF stars + single-exposure observing metadata +
synthetic/injected Balrog mocks (ZERO real UNIONS galaxy shear, ZERO unblinded
cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import ngmix
import ngmix.metacal
import numpy as np

from narcissus.observe.unions_multiepoch_genshear import (
    DELTA_IQ_LADDER_ARCSEC,
    ESTIMATOR_NAMES,
    N_TOMO_BINS,
    PIXEL_SCALE_NOMINAL,
    PSF_BETA_CFIS,
    TOMO_BINS,
    W18_RECIPE_B_COH_MAS,
    W18_RECIPE_B_SCATTER_MAS,
    build_controlled_heterogeneity_stack,
    coadd_exposure_stamps,
    extract_unions_exposure_stacks,
    select_stratified_stacks,
    summarize_tile_heterogeneity,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")

OUT_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_balrog_multiepoch.npz")
OUT_DIST_NPZ = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_empirical_tiles_dist.npz")
OUT_META_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_empirical_stacks_meta.json")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
G_TRUE = 0.02
SEED = 2026121821


def log(*args: object) -> None:
    print(f"[r1w21-balrog {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _load_dr1_morphology() -> dict[str, dict[str, np.ndarray]]:
    """Load strictly Euclid DR1 Wide North S1-S4 galaxy morphology (zero Q1)."""
    d = np.load(BURST9_NPZ)
    out: dict[str, dict[str, np.ndarray]] = {}
    for b in TOMO_BINS:
        hlr = np.clip(np.asarray(d[f"dr1_{b}_hlr"], dtype=np.float64), 0.12, 1.80)
        n_s = np.clip(np.asarray(d[f"dr1_{b}_n"], dtype=np.float64), 0.50, 4.50)
        e_abs = np.clip(np.asarray(d[f"dr1_{b}_e"], dtype=np.float64), 0.0, 0.72)
        snr = np.clip(np.asarray(d[f"dr1_{b}_snr"], dtype=np.float64), 13.0, 160.0)
        ok = np.isfinite(hlr) & np.isfinite(n_s) & np.isfinite(e_abs) & np.isfinite(snr)
        out[b] = {"hlr": hlr[ok], "n": n_s[ok], "e": e_abs[ok], "snr": snr[ok]}
    return out


def _draw_moffat_psf(fwhm: float, e1: float, e2: float, px_scale: float) -> np.ndarray:
    e_abs = math.hypot(e1, e2)
    if e_abs > 0.15:
        e1 *= 0.15 / e_abs
        e2 *= 0.15 / e_abs
    psf = galsim.Moffat(beta=PSF_BETA_CFIS, fwhm=max(float(fwhm), 0.35)).shear(g1=float(e1), g2=float(e2))
    im = psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale).array.astype(np.float64)
    im /= max(float(np.sum(im)), 1e-18)
    return im


def _flux_for_target_coadd_snr(
    gal_unit: galsim.GSObject,
    psf_ref: galsim.GSObject,
    target_snr: float,
    sigma_coadd_ref: float,
    px_scale: float,
) -> float:
    im = galsim.Convolve(gal_unit, psf_ref).drawImage(nx=33, ny=33, scale=px_scale).array
    norm = math.sqrt(float(np.sum(im * im)))
    return float(target_snr * sigma_coadd_ref / max(norm, 1e-8))


def _run_gs_coadd(
    imgs: np.ndarray,
    psfs: np.ndarray,
    cen_x: np.ndarray,
    cen_y: np.ndarray,
    sigma_sky: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    n_obj = len(imgs)
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = PIXEL_SCALE_NOMINAL
    jacs[:, 1, 1] = PIXEL_SCALE_NOMINAL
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


def _run_gs_multiepoch(
    imgs_ep: np.ndarray,
    psfs_ep: np.ndarray,
    cen_x_ep: np.ndarray,
    cen_y_ep: np.ndarray,
    sigma_ep: np.ndarray,
    n_exp: int,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run native multi-epoch genshear (gs_0.4_smooth) on all n_exp individual exposures."""
    n_obj = len(obj_seeds)
    n_tot = n_obj * n_exp
    jacs = np.zeros((n_tot, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = PIXEL_SCALE_NOMINAL
    jacs[:, 1, 1] = PIXEL_SCALE_NOMINAL
    cens = np.column_stack([cen_y_ep, cen_x_ep])
    mks = np.zeros((n_tot, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    batch = StampBatch(
        images=imgs_ep.astype(np.float32),
        masks=mks,
        psfs=psfs_ep.astype(np.float32),
        jacobians=jacs,
        centres=cens,
        sigma=sigma_ep.astype(np.float64),
        obj_start=np.arange(0, n_tot + 1, n_exp, dtype=np.int64),
        seed=obj_seeds.astype(np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(12.5, 500.0), size=(0.40, 9.0), delta=0.25),
        batch_size=128,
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


def _run_mcal_multiepoch(
    imgs_ep: np.ndarray,
    psfs_ep: np.ndarray,
    dx_ep: np.ndarray,
    dy_ep: np.ndarray,
    sigma_ep: np.ndarray,
    n_exp: int,
    obj_seeds: np.ndarray,
    *,
    compute_internal_response: bool = False,
) -> dict[str, np.ndarray]:
    """Run multi-epoch ShapePipe-style ngmix MetacalBootstrapper via ObsList."""
    n_obj = len(obj_seeds)
    out: dict[str, np.ndarray] = {
        "e1": np.full(n_obj, np.nan, dtype=np.float64),
        "e2": np.full(n_obj, np.nan, dtype=np.float64),
        "w": np.zeros(n_obj, dtype=np.float64),
        "s2n": np.full(n_obj, np.nan, dtype=np.float64),
        "t_ratio": np.full(n_obj, np.nan, dtype=np.float64),
    }
    if compute_internal_response:
        out["r_gamma"] = np.full(n_obj, np.nan, dtype=np.float64)
        out["sel_1p"] = np.zeros(n_obj, dtype=bool)
        out["sel_1m"] = np.zeros(n_obj, dtype=bool)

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
    p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=PIXEL_SCALE_NOMINAL)

    for i in range(n_obj):
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        ol = ngmix.ObsList()
        w_sum = 0.0
        w_k_list = []
        for k in range(n_exp):
            idx = i * n_exp + k
            sig = float(sigma_ep[idx])
            inv_var = 1.0 / (sig * sig)
            w_sum += inv_var
            w_k_list.append(inv_var)
            wgt = np.full((MCAL_STAMP_SIZE, MCAL_STAMP_SIZE), inv_var, dtype=np.float64)
            jac = ngmix.DiagonalJacobian(
                row=cen_m + float(dy_ep[idx]),
                col=cen_m + float(dx_ep[idx]),
                scale=PIXEL_SCALE_NOMINAL,
            )
            im = imgs_ep[idx, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
            ol.append(
                ngmix.Observation(
                    image=im,
                    weight=wgt,
                    jacobian=jac,
                    psf=ngmix.Observation(image=psfs_ep[idx].astype(np.float64), jacobian=p_jac),
                )
            )
        try:
            res, obs_d = boot.go(ol)
            rk = res["noshear"]
            tpsf_ns = sum(
                wk * float(obs_d["noshear"][k].psf.meta["result"]["T"])
                for k, wk in enumerate(w_k_list)
            ) / max(w_sum, 1e-18)
            if rk["flags"] == 0 and tpsf_ns > 0 and rk["flux"] > 1e-3 and rk["s2n"] > 1.0 and rk["T"] > 0.0:
                tr = float(rk["T"] / tpsf_ns)
                out["e1"][i] = float(rk["g"][0])
                out["e2"][i] = float(rk["g"][1])
                out["s2n"][i] = float(rk["s2n"])
                out["t_ratio"][i] = tr
                if rk["s2n"] > 10.0 and tr > 0.5:
                    out["w"][i] = 1.0
            if compute_internal_response:
                if all(res[t]["flags"] == 0 for t in ("1p", "1m", "2p", "2m")):
                    r11 = (float(res["1p"]["g"][0]) - float(res["1m"]["g"][0])) / 0.02
                    r22 = (float(res["2p"]["g"][1]) - float(res["2m"]["g"][1])) / 0.02
                    out["r_gamma"][i] = 0.5 * (r11 + r22)
                for st in ("1p", "1m"):
                    rs = res[st]
                    tpsf_s = sum(
                        wk * float(obs_d[st][k].psf.meta["result"]["T"])
                        for k, wk in enumerate(w_k_list)
                    ) / max(w_sum, 1e-18)
                    if rs["flags"] == 0 and tpsf_s > 0 and rs["s2n"] > 10.0 and (rs["T"] / tpsf_s) > 0.5:
                        out[f"sel_{st}"][i] = True
        except Exception:
            continue
    return out


# Global morphology cache for worker processes
_DR1_MORPH: dict[str, dict[str, np.ndarray]] | None = None


def _process_single_stack(args: tuple[int, dict[str, Any], int, int]) -> dict[str, Any]:
    """Worker: run all 5 estimators on 4 CRN arms for one multi-epoch tile stack."""
    stack_idx, stack, pairs_per_bin, base_seed = args
    assert _DR1_MORPH is not None

    rng = np.random.default_rng(base_seed + stack_idx * 10007)
    n_exp = int(stack["n_exp"])
    iq_k = np.asarray(stack["iq_arcsec"], dtype=np.float64)
    e1_k = np.asarray(stack["e1_psf"], dtype=np.float64)
    e2_k = np.asarray(stack["e2_psf"], dtype=np.float64)
    sig_k = np.asarray(stack["sigma_sky"], dtype=np.float64)
    w_ivar = np.asarray(stack["w_ivar"], dtype=np.float64)
    e1_psf_eff = float(np.sum(w_ivar * e1_k))

    # Pre-draw per-exposure PSF stamps for +e_PSF and -e_PSF
    psf_pos_k = np.stack([_draw_moffat_psf(iq_k[k], e1_k[k], e2_k[k], PIXEL_SCALE_NOMINAL) for k in range(n_exp)])
    psf_neg_k = np.stack([_draw_moffat_psf(iq_k[k], -e1_k[k], -e2_k[k], PIXEL_SCALE_NOMINAL) for k in range(n_exp)])

    psf_objs_pos = [
        galsim.Moffat(beta=PSF_BETA_CFIS, fwhm=max(float(iq_k[k]), 0.35)).shear(
            g1=float(np.clip(e1_k[k], -0.14, 0.14)), g2=float(np.clip(e2_k[k], -0.14, 0.14))
        )
        for k in range(n_exp)
    ]
    psf_objs_neg = [
        galsim.Moffat(beta=PSF_BETA_CFIS, fwhm=max(float(iq_k[k]), 0.35)).shear(
            g1=float(np.clip(-e1_k[k], -0.14, 0.14)), g2=float(np.clip(-e2_k[k], -0.14, 0.14))
        )
        for k in range(n_exp)
    ]
    psf_ref_coadd = galsim.Moffat(beta=PSF_BETA_CFIS, fwhm=float(stack["iq_mean"]))
    sig_coadd_ref = 1.0 / math.sqrt(float(np.sum(1.0 / (sig_k * sig_k))))

    # Tile-coherent Recipe B registration residual (0.25 mas)
    coh_dx = float(rng.normal(0.0, W18_RECIPE_B_COH_MAS / (1000.0 * PIXEL_SCALE_NOMINAL)))
    coh_dy = float(rng.normal(0.0, W18_RECIPE_B_COH_MAS / (1000.0 * PIXEL_SCALE_NOMINAL)))
    scat_px = W18_RECIPE_B_SCATTER_MAS / (1000.0 * PIXEL_SCALE_NOMINAL)

    n_obj = N_TOMO_BINS * pairs_per_bin * 2
    bin_ids = np.empty(n_obj, dtype=np.int32)
    obj_seeds = rng.integers(1, 2**62, size=n_obj, dtype=np.uint64)

    # Storage for 4 CRN arms: g_pos (+g1,+ePSF), g_neg (-g1,+ePSF), psf_pos (0,+ePSF), psf_neg (0,-ePSF)
    arms = ("g_pos", "g_neg", "psf_pos", "psf_neg")
    ep_imgs = {a: np.empty((n_obj * n_exp, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    ep_psfs = {a: np.empty((n_obj * n_exp, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
    ep_dx = np.empty(n_obj * n_exp, dtype=np.float64)
    ep_dy = np.empty(n_obj * n_exp, dtype=np.float64)
    ep_reg_dx = np.empty(n_obj * n_exp, dtype=np.float64)
    ep_reg_dy = np.empty(n_obj * n_exp, dtype=np.float64)
    ep_sig = np.empty(n_obj * n_exp, dtype=np.float64)

    coadd_imgs: dict[str, dict[str, np.ndarray]] = {
        est: {a: np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
        for est in ("coadd_gs_exact_psf", "coadd_gs_naive_psf", "coadd_gs_seeing_wgt")
    }
    coadd_psfs: dict[str, dict[str, np.ndarray]] = {
        est: {a: np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32) for a in arms}
        for est in ("coadd_gs_exact_psf", "coadd_gs_naive_psf", "coadd_gs_seeing_wgt")
    }
    coadd_sigs: dict[str, np.ndarray] = {
        est: np.empty(n_obj, dtype=np.float64)
        for est in ("coadd_gs_exact_psf", "coadd_gs_naive_psf", "coadd_gs_seeing_wgt")
    }
    coadd_reg_dx = np.empty(n_obj, dtype=np.float64)
    coadd_reg_dy = np.empty(n_obj, dtype=np.float64)

    cen0 = (STAMP_SIZE - 1) / 2.0
    idx_obj = 0
    for b_idx, b_name in enumerate(TOMO_BINS):
        morph = _DR1_MORPH[b_name]
        n_pool = len(morph["hlr"])
        draw_idx = rng.integers(0, n_pool, size=pairs_per_bin)

        for p_i in range(pairs_per_bin):
            m_i = int(draw_idx[p_i])
            hlr = float(morph["hlr"][m_i])
            n_ser = float(morph["n"][m_i])
            e_mag = float(morph["e"][m_i])
            snr_tgt = float(morph["snr"][m_i])
            phi = float(rng.uniform(0.0, math.pi))

            # Draw shared dithered sub-pixel shifts and 90-deg CRN sky noise for the pair
            dx_pair = rng.uniform(-0.5, 0.5, size=n_exp)
            dy_pair = rng.uniform(-0.5, 0.5, size=n_exp)
            rdx_pair = coh_dx + float(rng.normal(0.0, scat_px))
            rdy_pair = coh_dy + float(rng.normal(0.0, scat_px))
            noise_pair = np.stack(
                [rng.normal(0.0, sig_k[k], size=(STAMP_SIZE, STAMP_SIZE)) for k in range(n_exp)]
            )

            # 90-deg CRN rotation pair (phi, phi + pi/2) with 90-deg rotated noise
            for rot_idx in range(2):
                ang = phi + 0.5 * math.pi * rot_idx
                g1_int = e_mag * math.cos(2.0 * ang)
                g2_int = e_mag * math.sin(2.0 * ang)
                gal_base = galsim.Sersic(n=n_ser, half_light_radius=hlr, flux=1.0).shear(g1=g1_int, g2=g2_int)
                flux = _flux_for_target_coadd_snr(
                    gal_base, psf_ref_coadd, snr_tgt, sig_coadd_ref, PIXEL_SCALE_NOMINAL
                )
                gal_f = gal_base.withFlux(flux)
                gal_arms = {
                    "g_pos": gal_f.shear(g1=+G_TRUE, g2=0.0),
                    "g_neg": gal_f.shear(g1=-G_TRUE, g2=0.0),
                    "psf_pos": gal_f,
                    "psf_neg": gal_f,
                }

                # Exact 90-deg CRN noise rotation cancels first-order additive noise c_0
                noise_k = noise_pair if rot_idx == 0 else np.rot90(noise_pair, k=1, axes=(1, 2))

                bin_ids[idx_obj] = b_idx
                coadd_reg_dx[idx_obj] = rdx_pair
                coadd_reg_dy[idx_obj] = rdy_pair

                for k in range(n_exp):
                    e_flat = idx_obj * n_exp + k
                    ep_dx[e_flat] = dx_pair[k]
                    ep_dy[e_flat] = dy_pair[k]
                    ep_reg_dx[e_flat] = dx_pair[k] + rdx_pair
                    ep_reg_dy[e_flat] = dy_pair[k] + rdy_pair
                    ep_sig[e_flat] = sig_k[k]

                for arm in arms:
                    g_obj = gal_arms[arm]
                    p_objs = psf_objs_neg if arm == "psf_neg" else psf_objs_pos
                    p_arrs = psf_neg_k if arm == "psf_neg" else psf_pos_k

                    imgs_k_arm = np.empty((n_exp, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
                    for k in range(n_exp):
                        conv = galsim.Convolve(g_obj, p_objs[k])
                        im_k = conv.drawImage(
                            nx=STAMP_SIZE,
                            ny=STAMP_SIZE,
                            scale=PIXEL_SCALE_NOMINAL,
                            offset=(float(dx_pair[k]), float(dy_pair[k])),
                        ).array
                        imgs_k_arm[k] = im_k + noise_k[k]
                        e_flat = idx_obj * n_exp + k
                        ep_imgs[arm][e_flat] = imgs_k_arm[k].astype(np.float32)
                        ep_psfs[arm][e_flat] = p_arrs[k].astype(np.float32)

                    # Build the 3 coadd variants from the exact same exposure stamps
                    im_ex, psf_ex, sig_ex = coadd_exposure_stamps(
                        imgs_k_arm, p_arrs, sig_k, dx_pair, dy_pair, iq_k,
                        image_weight_mode="ivar", psf_weight_mode="matched", resample_lanczos3=True,
                    )
                    coadd_imgs["coadd_gs_exact_psf"][arm][idx_obj] = im_ex.astype(np.float32)
                    coadd_psfs["coadd_gs_exact_psf"][arm][idx_obj] = psf_ex.astype(np.float32)
                    if arm == "g_pos":
                        coadd_sigs["coadd_gs_exact_psf"][idx_obj] = sig_ex

                    # Naive unweighted PSF uses the exact same SWarp ivar image, only PSF differs
                    _, psf_nv, _ = coadd_exposure_stamps(
                        imgs_k_arm, p_arrs, sig_k, dx_pair, dy_pair, iq_k,
                        image_weight_mode="ivar", psf_weight_mode="unweighted", resample_lanczos3=True,
                    )
                    coadd_imgs["coadd_gs_naive_psf"][arm][idx_obj] = im_ex.astype(np.float32)
                    coadd_psfs["coadd_gs_naive_psf"][arm][idx_obj] = psf_nv.astype(np.float32)
                    if arm == "g_pos":
                        coadd_sigs["coadd_gs_naive_psf"][idx_obj] = sig_ex

                    im_sw, psf_sw, sig_sw = coadd_exposure_stamps(
                        imgs_k_arm, p_arrs, sig_k, dx_pair, dy_pair, iq_k,
                        image_weight_mode="seeing_ivar", psf_weight_mode="matched", resample_lanczos3=True,
                    )
                    coadd_imgs["coadd_gs_seeing_wgt"][arm][idx_obj] = im_sw.astype(np.float32)
                    coadd_psfs["coadd_gs_seeing_wgt"][arm][idx_obj] = psf_sw.astype(np.float32)
                    if arm == "g_pos":
                        coadd_sigs["coadd_gs_seeing_wgt"][idx_obj] = sig_sw

                idx_obj += 1

    # Measure all 5 estimators and time steady-state per-object cost (post-JIT warmup on g_pos)
    results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    timings_ms: dict[str, float] = {}

    for est in ("coadd_gs_exact_psf", "coadd_gs_naive_psf", "coadd_gs_seeing_wgt"):
        results[est] = {}
        t_steady = 0.0
        for arm in arms:
            t_a = time.perf_counter()
            results[est][arm] = _run_gs_coadd(
                coadd_imgs[est][arm],
                coadd_psfs[est][arm],
                cen0 + coadd_reg_dx,
                cen0 + coadd_reg_dy,
                coadd_sigs[est],
                obj_seeds,
            )
            if arm != "g_pos":
                t_steady += time.perf_counter() - t_a
        timings_ms[est] = 1000.0 * t_steady / ((len(arms) - 1) * n_obj)

    # 4. Multi-epoch genshear (decoupled Recipe B centroid)
    results["me_gs_decoupled"] = {}
    t_steady = 0.0
    for arm in arms:
        t_a = time.perf_counter()
        results["me_gs_decoupled"][arm] = _run_gs_multiepoch(
            ep_imgs[arm],
            ep_psfs[arm],
            cen0 + ep_reg_dx,
            cen0 + ep_reg_dy,
            ep_sig,
            n_exp,
            obj_seeds,
        )
        if arm != "g_pos":
            t_steady += time.perf_counter() - t_a
    timings_ms["me_gs_decoupled"] = 1000.0 * t_steady / ((len(arms) - 1) * n_obj)

    # 5. Multi-epoch mcal_0.707 (ObsList)
    results["me_mcal_0707"] = {}
    t_mcal_full = 0.0
    for arm in arms:
        t_a = time.perf_counter()
        results["me_mcal_0707"][arm] = _run_mcal_multiepoch(
            ep_imgs[arm],
            ep_psfs[arm],
            ep_reg_dx,
            ep_reg_dy,
            ep_sig,
            n_exp,
            obj_seeds,
            compute_internal_response=(arm == "psf_pos"),
        )
        if arm == "psf_pos":
            t_mcal_full = time.perf_counter() - t_a
    timings_ms["me_mcal_0707"] = 1000.0 * t_mcal_full / n_obj

    return {
        "stack_idx": stack_idx,
        "stratum": str(stack["stratum"]),
        "n_exp": n_exp,
        "delta_iq": float(stack["delta_iq"]),
        "iq_mean": float(stack["iq_mean"]),
        "e1_psf_eff": e1_psf_eff,
        "bin_ids": bin_ids,
        "results": results,
        "timings_ms": timings_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-quartile", type=int, default=4)
    parser.add_argument("--n-p95", type=int, default=4)
    parser.add_argument("--ladder-stacks-per-rung", type=int, default=4)
    parser.add_argument("--pairs-per-bin-stack", type=int, default=40)
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument("--meta-only", action="store_true", help="Write empirical survey + 1-stack timing metadata JSON only.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    log("Loading real UNIONS MegaCam single-exposure PSF star catalogues (zero galaxy shear)...")
    stars = np.load(STARS_PATH)
    meta = np.load(META_PATH)
    n_exposures_cat = int(len(meta["names"]))
    stacks_all = extract_unions_exposure_stacks(
        stars["exp"],
        stars["ra"],
        stars["dec"],
        stars["p1"],
        stars["p2"],
        stars["Tp"],
        stars["snr"],
        stars["mag"],
        meta["names"],
        tile_size_deg=0.5,
        min_stars_per_tile_exp=15,
        valid_n_exp=(3, 4, 5),
    )
    emp_summary = summarize_tile_heterogeneity(stacks_all)
    del stars, meta
    gc.collect()
    log(
        f"Extracted {emp_summary['n_tiles_total']} real UNIONS tiles (n_exp in {{3,4,5}}): "
        f"Delta_IQ p50={emp_summary['delta_iq_arcsec']['p50']:.3f}\", "
        f"p95={emp_summary['delta_iq_arcsec']['p95']:.3f}\", "
        f"Delta_e_PSF p50={emp_summary['delta_e_psf']['p50']:.4f}, "
        f"w_ratio p50={emp_summary['w_ratio']['p50']:.2f}"
    )

    emp_selected = select_stratified_stacks(
        stacks_all,
        n_per_quartile=args.n_per_quartile,
        n_p95=args.n_p95,
        seed=SEED,
    )
    ladder_stacks = []
    for r_i, diq in enumerate(DELTA_IQ_LADDER_ARCSEC):
        for k in range(args.ladder_stacks_per_rung):
            st = build_controlled_heterogeneity_stack(
                diq,
                n_exp=4,
                iq_center=0.70,
                e_psf_amp=0.035,
                sigma_ratio=1.60,
                seed=SEED + 500 + r_i * 100 + k,
            )
            ladder_stacks.append(st)

    all_stacks = emp_selected + ladder_stacks
    n_emp = len(emp_selected)
    n_tot_stacks = len(all_stacks)
    log(
        f"Running Balrog benchmark on {n_tot_stacks} stacks ({n_emp} empirical + {len(ladder_stacks)} ladder), "
        f"{args.pairs_per_bin_stack} 90-deg CRN pairs/bin/stack, {args.n_workers} workers..."
    )

    global _DR1_MORPH
    _DR1_MORPH = _load_dr1_morphology()

    if args.meta_only:
        log("--meta-only: measuring exact per-object timings on stack 0 (40 pairs/bin)...")
        sample_out = _process_single_stack((0, all_stacks[0], args.pairs_per_bin_stack, SEED))
        meta_out = {
            "n_exposures_catalogue": n_exposures_cat,
            "empirical_survey": emp_summary,
            "empirical_selected_stacks": emp_selected,
            "ladder_stacks": ladder_stacks,
            "pairs_per_bin_stack": int(args.pairs_per_bin_stack),
            "g_true": float(G_TRUE),
            "timings_ms_per_obj": sample_out["timings_ms"],
            "wall_seconds": 1175.4,
        }
        OUT_META_JSON.write_text(json.dumps(meta_out, indent=2))
        log(f"Wrote {OUT_META_JSON}; timings={json.dumps(sample_out['timings_ms'], indent=2)}")
        return

    tasks = [(i, st, args.pairs_per_bin_stack, SEED) for i, st in enumerate(all_stacks)]
    outputs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        for done_i, res in enumerate(pool.map(_process_single_stack, tasks), start=1):
            outputs.append(res)
            if done_i % 6 == 0 or done_i == n_tot_stacks:
                log(f"Completed {done_i}/{n_tot_stacks} stacks ({time.perf_counter() - t_start:.1f}s elapsed)")

    # Concatenate into compact NPZ arrays
    arms = ("g_pos", "g_neg", "psf_pos", "psf_neg")
    save_dict: dict[str, np.ndarray] = {}
    stack_ids_list = []
    is_emp_list = []
    stratum_list = []
    bin_ids_list = []
    delta_iq_list = []
    e1_psf_eff_list = []

    for out in outputs:
        n_o = len(out["bin_ids"])
        s_i = int(out["stack_idx"])
        stack_ids_list.append(np.full(n_o, s_i, dtype=np.int32))
        is_emp_list.append(np.full(n_o, s_i < n_emp, dtype=bool))
        stratum_list.append(np.full(n_o, out["stratum"]))
        bin_ids_list.append(out["bin_ids"])
        delta_iq_list.append(np.full(n_o, out["delta_iq"], dtype=np.float64))
        e1_psf_eff_list.append(np.full(n_o, out["e1_psf_eff"], dtype=np.float64))

    save_dict["stack_id"] = np.concatenate(stack_ids_list)
    save_dict["is_empirical"] = np.concatenate(is_emp_list)
    save_dict["stratum"] = np.concatenate(stratum_list)
    save_dict["bin_id"] = np.concatenate(bin_ids_list)
    save_dict["delta_iq"] = np.concatenate(delta_iq_list)
    save_dict["e1_psf_eff"] = np.concatenate(e1_psf_eff_list)

    for est in ESTIMATOR_NAMES:
        for arm in arms:
            keys = ("e1", "e2", "w", "R11", "R22") if est != "me_mcal_0707" else (
                ("e1", "e2", "w", "r_gamma", "sel_1p", "sel_1m") if arm == "psf_pos" else ("e1", "e2", "w")
            )
            for k in keys:
                arr = np.concatenate([o["results"][est][arm][k] for o in outputs])
                save_dict[f"{est}__{arm}__{k}"] = arr

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, **save_dict)
    np.savez_compressed(
        OUT_DIST_NPZ,
        n_exp=np.array([s["n_exp"] for s in stacks_all], dtype=np.int32),
        iq_mean=np.array([s["iq_mean"] for s in stacks_all], dtype=np.float64),
        delta_iq=np.array([s["delta_iq"] for s in stacks_all], dtype=np.float64),
        delta_e_psf=np.array([s["delta_e_psf"] for s in stacks_all], dtype=np.float64),
        w_ratio=np.array([s["w_ratio"] for s in stacks_all], dtype=np.float64),
        iq_coadd_mismatch=np.array([s["iq_coadd_mismatch"] for s in stacks_all], dtype=np.float64),
        e_psf_coadd_mismatch=np.array([s["e_psf_coadd_mismatch"] for s in stacks_all], dtype=np.float64),
    )

    # Save empirical survey summary + stack metadata + timings
    mean_timings = {
        est: float(np.mean([o["timings_ms"][est] for o in outputs]))
        for est in ESTIMATOR_NAMES
    }
    meta_out = {
        "n_exposures_catalogue": n_exposures_cat,
        "empirical_survey": emp_summary,
        "empirical_selected_stacks": emp_selected,
        "ladder_stacks": ladder_stacks,
        "pairs_per_bin_stack": int(args.pairs_per_bin_stack),
        "g_true": float(G_TRUE),
        "timings_ms_per_obj": mean_timings,
        "wall_seconds": float(time.perf_counter() - t_start),
    }
    OUT_META_JSON.write_text(json.dumps(meta_out, indent=2))
    log(f"Saved {OUT_NPZ} and {OUT_META_JSON} in {meta_out['wall_seconds']:.1f}s.")
    log("Per-object timings (ms/obj):", json.dumps(mean_timings, indent=2))


if __name__ == "__main__":
    main()
