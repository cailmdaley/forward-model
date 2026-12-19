#!/usr/bin/env python3
"""Curiosity Delta Burst 15 — Stage 2: Controlled 90°-CRN Injected-Mock Shear &
Selection Bias Across `N_exp` Noise-Variance and PSF-Discontinuity Steps
(`gs_0.4_smooth` vs `mcal_0.707`).

Tests four controlled physical arms with strictly Euclid DR1 S1-S4 galaxy morphology
(Delta Burst 9 `burst9_dr1_empirical_samples.npz` — ZERO Euclid Q1!) and exact
90-degree CRN paired-shear cancellation on BOTH shear axes (`+g1/-g1` and `+g2/-g2`):

  1. `pure_noise_5to4`: Pure noise-variance step `N_exp = 5 -> 4` (σ_low/σ_high = √(5/4)),
     identical PSF on both sides.
  2. `pure_noise_5to3`: Stronger pure noise-variance step `N_exp = 5 -> 3` (√(5/3)),
     identical PSF on both sides.
  3. `pure_psf_5to4_rand`: Pure PSF-discontinuity step (`N_exp = 5 -> 4`, uniform noise,
     piecewise-constant coadd PSF jump drawn from Stage 1's empirical UNIONS exposure-to-
     exposure scatter, smooth coadd PSF model passed to estimator).
  4. `pure_psf_5to4_coh`: Coherent `+1σ` worse-seeing & `+1σ` e1 PSF jump stress test
     across the step (measures local worst-case coherent gap bias).
  5. `combined_real_tile`: Actual real UNIONS CFIS tile sky+weight stamps harvested in
     Stage 1 at `d_edge ∈ [0, 1, 2, 3, 5, 8]"` from 24 diverse tiles + DES Y3/Y6
     noise-replacement uberseg (Pruned #10) + empirical `N_exp = 5 -> 4` PSF jump!

Integrates every arm's distance-dependent `(Δe1, Δe2, Δm1, Δm2)` against Stage 1's
real UNIONS footprint edge-distance histogram to deliver a decisive verdict.

HARD BLINDING WALL: Strictly injected mocks + source-free real-sky background stamps.
ZERO real UNIONS galaxy shear (`e1`, `e2`) is ever loaded, computed, or plotted.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import galsim
import ngmix
import ngmix.metacal
import numpy as np
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
from scipy import ndimage

from narcissus.images.psf.coadd_boundary_forensics import (
    MEGAMCAM_PIXEL_SCALE_ARCSEC,
    compute_crn_shear_bias,
    project_bias_over_footprint,
    synthesize_stepped_weight_stamp,
)

DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
BURST9_NPZ = DELTA_DIR / "burst9_dr1_empirical_samples.npz"
STAGE1_JSON = DELTA_DIR / "burst15_weight_edges_and_stars.json"
STAGE1_STAMPS = DELTA_DIR / "burst15_real_edge_stamps.npz"

STAMP_SIZE = 63
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PX_SCALE = MEGAMCAM_PIXEL_SCALE_ARCSEC
G_TRUE = 0.02
N_PAIRS = 1000  # 1000 90-deg CRN pairs = 2000 galaxies per (+g/-g) arm!
SYNTH_DISTS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0)
REAL_DISTS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0)


def log(msg: str) -> None:
    print(f"[Burst 15 Stage 2] {msg}", flush=True)


def _uberseg_noise_replace(
    img: np.ndarray,
    sigma_sky: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """DES Y3/Y6 noise-replacement uberseg (Pruned #10: never hard-mask genshear)."""
    ny, nx = img.shape
    border = np.concatenate([img[:3, :].ravel(), img[-3:, :].ravel(), img[3:-3, :3].ravel(), img[3:-3, -3:].ravel()])
    sub = img - float(np.median(border))
    sm = ndimage.gaussian_filter(sub, sigma=1.5)
    sm_sig = sigma_sky / (2.0 * np.sqrt(np.pi) * 1.5)
    det = sm > (3.5 * sm_sig)
    labeled, n_seg = ndimage.label(det, structure=np.ones((3, 3), dtype=int))
    if n_seg <= 1:
        return sub
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    # Find central segment
    c_lab = 0
    best_d2 = 1e9
    for lab in range(1, n_seg + 1):
        ys, xs = np.where(labeled == lab)
        if len(ys) < 5:
            labeled[labeled == lab] = 0
            continue
        d2 = float(np.min((ys - cy) ** 2 + (xs - cx) ** 2))
        if d2 < best_d2 and d2 <= 16.0:
            best_d2 = d2
            c_lab = lab
    if c_lab == 0:
        return sub
    other = (labeled > 0) & (labeled != c_lab)
    if not np.any(other):
        return sub
    d_cen = ndimage.distance_transform_edt(labeled != c_lab)
    d_oth = ndimage.distance_transform_edt(~other)
    nbr_mask = other | (d_oth < d_cen)
    # Never mask core 3 px around center
    yy, xx = np.mgrid[0:ny, 0:nx]
    nbr_mask &= ((yy - cy) ** 2 + (xx - cx) ** 2) > 9.0
    if not np.any(nbr_mask):
        return sub
    out = sub.copy()
    out[nbr_mask] = rng.normal(0.0, sigma_sky, size=int(np.sum(nbr_mask)))
    return out


def sample_dr1_population(n_pairs: int, seed: int = 20261216) -> dict[str, np.ndarray]:
    """Sample strictly Euclid DR1 S1-S4 galaxy morphologies (ZERO Q1!) as 90-deg CRN pairs."""
    rng = np.random.default_rng(seed)
    d = np.load(BURST9_NPZ)
    # Pool equal weights across S1-S4 (UNIONS tomographic bins)
    hlrs, ns, es, snrs = [], [], [], []
    per_bin = n_pairs // 4
    for bi, bname in enumerate(("S1", "S2", "S3", "S4")):
        k = per_bin if bi < 3 else (n_pairs - 3 * per_bin)
        h = d[f"dr1_{bname}_hlr"].astype(np.float64)
        n = d[f"dr1_{bname}_n"].astype(np.float64)
        e = d[f"dr1_{bname}_e"].astype(np.float64)
        s = d[f"dr1_{bname}_snr"].astype(np.float64)
        ok = np.isfinite(h) & np.isfinite(n) & np.isfinite(e) & np.isfinite(s) & (h > 0.08) & (h < 2.0) & (s > 10.0) & (s < 200.0)
        idx = rng.integers(0, int(np.sum(ok)), size=k)
        hlrs.append(h[ok][idx])
        ns.append(np.clip(n[ok][idx], 0.5, 4.0))
        es.append(np.clip(e[ok][idx], 0.0, 0.70))
        snrs.append(s[ok][idx])

    hlr_p = np.concatenate(hlrs)
    n_p = np.concatenate(ns)
    e_p = np.concatenate(es)
    snr_p = np.concatenate(snrs)
    phi_p = rng.uniform(0.0, np.pi, size=n_pairs)
    dx_p = rng.uniform(-0.5, 0.5, size=n_pairs)
    dy_p = rng.uniform(-0.5, 0.5, size=n_pairs)

    # Expand into 90-degree rotated pairs (2 * n_pairs objects)
    hlr = np.repeat(hlr_p, 2)
    sersic_n = np.repeat(n_p, 2)
    e_mag = np.repeat(e_p, 2)
    snr = np.repeat(snr_p, 2)
    phi = np.empty(2 * n_pairs, dtype=np.float64)
    phi[0::2] = phi_p
    phi[1::2] = phi_p + 0.5 * np.pi
    dx = np.repeat(dx_p, 2)
    dy = np.repeat(dy_p, 2)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int64), 2)
    obj_seeds = rng.integers(1, 2**31 - 1, size=2 * n_pairs, dtype=np.int64)

    return {
        "hlr": hlr,
        "sersic_n": sersic_n,
        "e1_int": e_mag * np.cos(2.0 * phi),
        "e2_int": e_mag * np.sin(2.0 * phi),
        "snr": snr,
        "dx": dx,
        "dy": dy,
        "pair_id": pair_id,
        "obj_seeds": obj_seeds,
    }


def _render_chunk(args: tuple) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render 4 shear-arm noiseless galaxy stamps + model PSF stamps for a chunk."""
    os.environ["OMP_NUM_THREADS"] = "1"
    (
        s0, hlr, sersic_n, e1_int, e2_int, snr, dx, dy,
        T_high, e1_high, e2_high, dT_low, de1_low, de2_low,
        low_side_mask, sigma_ref,
    ) = args
    n_c = len(hlr)
    g_arms = ((G_TRUE, 0.0), (-G_TRUE, 0.0), (0.0, G_TRUE), (0.0, -G_TRUE))
    imgs = np.empty((4, n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    psfs = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    has_psf_jump = bool(
        np.any(np.abs(dT_low) > 0) or np.any(np.abs(de1_low) > 0) or np.any(np.abs(de2_low) > 0)
    )
    has_low_mask = low_side_mask is not None and bool(np.any(low_side_mask))

    for i in range(n_c):
        # High-N_exp PSF (Moffat beta=3.5 matching MegaCam)
        sig_h = np.sqrt(max(float(T_high[i]) / 2.0, 0.02))
        fwhm_h = 2.35482 * sig_h
        psf_h = galsim.Moffat(beta=3.5, fwhm=fwhm_h).shear(g1=float(e1_high[i]), g2=float(e2_high[i]))

        if has_psf_jump and has_low_mask:
            T_l = max(float(T_high[i]) * (1.0 + float(dT_low[i])), 0.04)
            sig_l = np.sqrt(T_l / 2.0)
            psf_l = galsim.Moffat(beta=3.5, fwhm=2.35482 * sig_l).shear(
                g1=float(np.clip(e1_high[i] + de1_low[i], -0.20, 0.20)),
                g2=float(np.clip(e2_high[i] + de2_low[i], -0.20, 0.20)),
            )
            # Smooth coadd PSF model = average of the two sides (PSFEx smooths over the gap!)
            T_m = 0.5 * (float(T_high[i]) + T_l)
            e1_m = float(e1_high[i]) + 0.5 * float(de1_low[i])
            e2_m = float(e2_high[i]) + 0.5 * float(de2_low[i])
            psf_mod = galsim.Moffat(beta=3.5, fwhm=2.35482 * np.sqrt(T_m / 2.0)).shear(g1=e1_m, g2=e2_m)
        else:
            psf_l = psf_h
            psf_mod = psf_h

        p_im = psf_mod.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PX_SCALE).array
        p_sum = float(np.sum(p_im))
        psfs[i] = (p_im / p_sum).astype(np.float32)

        # Base galaxy profile (flux=1 initially, scaled to target SNR)
        gal0 = galsim.Sersic(n=float(sersic_n[i]), half_light_radius=float(hlr[i])).shear(
            g1=float(e1_int[i]), g2=float(e2_int[i])
        )
        # Calibrate flux from unsheared high-side image so SNR is exact
        ref_im = galsim.Convolve(gal0, psf_h).shift(float(dx[i]) * PX_SCALE, float(dy[i]) * PX_SCALE).drawImage(
            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PX_SCALE
        ).array
        norm_snr = float(np.sqrt(np.sum(ref_im * ref_im))) / float(sigma_ref[i])
        flux = float(snr[i]) / max(norm_snr, 1e-9)

        for ai, (g1_s, g2_s) in enumerate(g_arms):
            g_sh = gal0.withFlux(flux).shear(g1=g1_s, g2=g2_s).shift(float(dx[i]) * PX_SCALE, float(dy[i]) * PX_SCALE)
            im_h = galsim.Convolve(g_sh, psf_h).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PX_SCALE).array
            if has_psf_jump and has_low_mask:
                im_l = galsim.Convolve(g_sh, psf_l).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PX_SCALE).array
                if low_side_mask.ndim == 3:
                    im_tot = np.where(low_side_mask[i], im_l, im_h)
                else:
                    im_tot = np.where(low_side_mask, im_l, im_h)
            else:
                im_tot = im_h
            imgs[ai, i] = im_tot.astype(np.float32)

    return s0, imgs, psfs


def _metacal_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix GaussFit Metacal with exact per-object CRN `fixnoise`."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs, wgts, psfs, dx, dy, obj_seeds = args
    n_c = len(imgs)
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

    keys = (
        "flags", "e1", "e2", "e1_1p", "e1_1m", "e2_2p", "e2_2m",
        "snr", "snr_1p", "snr_1m", "snr_2p", "snr_2m",
        "Tratio", "Tratio_1p", "Tratio_1m", "Tratio_2p", "Tratio_2m",
    )
    cols = {k: (np.ones(n_c, dtype=np.int32) if k == "flags" else np.full(n_c, np.nan)) for k in keys}
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0
    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2

    for i in range(n_c):
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        im = imgs[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        wgt = wgts[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy[i]), col=cen_m + float(dx[i]), scale=PX_SCALE)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=PX_SCALE)
        psf_obs = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
        obs = ngmix.Observation(image=im, weight=wgt, jacobian=jac, psf=psf_obs)
        try:
            res, obs_dict = boot.go(obs)
            ns, r1p, r1m, r2p, r2m = res["noshear"], res["1p"], res["1m"], res["2p"], res["2m"]
            if (
                ns["flags"] == 0 and r1p["flags"] == 0 and r1m["flags"] == 0
                and r2p["flags"] == 0 and r2m["flags"] == 0
            ):
                t_ns = float(obs_dict["noshear"].psf.meta["result"]["T"])
                t_1p = float(obs_dict["1p"].psf.meta["result"]["T"])
                t_1m = float(obs_dict["1m"].psf.meta["result"]["T"])
                t_2p = float(obs_dict["2p"].psf.meta["result"]["T"])
                t_2m = float(obs_dict["2m"].psf.meta["result"]["T"])
                if min(t_ns, t_1p, t_1m, t_2p, t_2m) <= 0:
                    continue
                cols["flags"][i] = 0
                cols["e1"][i] = float(ns["g"][0])
                cols["e2"][i] = float(ns["g"][1])
                cols["e1_1p"][i] = float(r1p["g"][0])
                cols["e1_1m"][i] = float(r1m["g"][0])
                cols["e2_2p"][i] = float(r2p["g"][1])
                cols["e2_2m"][i] = float(r2m["g"][1])
                cols["snr"][i] = float(ns["s2n"])
                cols["snr_1p"][i] = float(r1p["s2n"])
                cols["snr_1m"][i] = float(r1m["s2n"])
                cols["snr_2p"][i] = float(r2p["s2n"])
                cols["snr_2m"][i] = float(r2m["s2n"])
                cols["Tratio"][i] = float(ns["T"] / t_ns)
                cols["Tratio_1p"][i] = float(r1p["T"] / t_1p)
                cols["Tratio_1m"][i] = float(r1m["T"] / t_1m)
                cols["Tratio_2p"][i] = float(r2p["T"] / t_2p)
                cols["Tratio_2m"][i] = float(r2m["T"] / t_2m)
        except Exception:
            continue
    return s0, cols


def _calibrate_mcal_pair(mc_p: dict, mc_m: dict, pair_id: np.ndarray, axis: int) -> dict[str, float]:
    """Compute Metacal mcal_0.707 (R_shear + R_sel) bias for a (+g, -g) pair."""
    def _sel(mc: dict, suffix: str = "") -> np.ndarray:
        snr = mc[f"snr{suffix}"]
        tr = mc[f"Tratio{suffix}"]
        return (mc["flags"] == 0) & np.isfinite(snr) & np.isfinite(tr) & (snr > 10.0) & (tr > 0.707)

    sp = _sel(mc_p)
    sm = _sel(mc_m)
    R11_p = (mc_p["e1_1p"] - mc_p["e1_1m"]) / 0.02
    R11_m = (mc_m["e1_1p"] - mc_m["e1_1m"]) / 0.02
    R22_p = (mc_p["e2_2p"] - mc_p["e2_2m"]) / 0.02
    R22_m = (mc_m["e2_2p"] - mc_m["e2_2m"]) / 0.02

    # Selection response R_sel (standard Sheldon & Huff 2017)
    def _rsel(mc: dict) -> tuple[float, float]:
        s1p, s1m = _sel(mc, "_1p"), _sel(mc, "_1m")
        s2p, s2m = _sel(mc, "_2p"), _sel(mc, "_2m")
        r1 = (float(np.mean(mc["e1"][s1p])) - float(np.mean(mc["e1"][s1m]))) / 0.02 if (np.any(s1p) and np.any(s1m)) else 0.0
        r2 = (float(np.mean(mc["e2"][s2p])) - float(np.mean(mc["e2"][s2m]))) / 0.02 if (np.any(s2p) and np.any(s2m)) else 0.0
        return r1, r2

    rs1_p, rs2_p = _rsel(mc_p)
    rs1_m, rs2_m = _rsel(mc_m)
    res = compute_crn_shear_bias(
        mc_p["e1"], mc_m["e1"], mc_p["e2"], mc_m["e2"],
        R11_p + rs1_p, R11_m + rs1_m, R22_p + rs2_p, R22_m + rs2_m,
        pair_id, g_true=G_TRUE,
        w_p=sp.astype(np.float64), w_m=sm.astype(np.float64),
        axis=axis, n_jackknife=20,
    )
    res["det_frac"] = float(0.5 * (np.mean(sp) + np.mean(sm)))
    return res


def _run_genshear(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    sigma_sky: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run gs_0.4_smooth (genshear Moments) matching River 1 Wave 9."""
    n_obj = len(imgs)
    half = (STAMP_SIZE - 1) / 2.0
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = PX_SCALE
    jacs[:, 1, 1] = PX_SCALE
    cens = np.column_stack([half + dy, half + dx])
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool),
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


def _calibrate_gs_pair(gs_p: dict, gs_m: dict, pair_id: np.ndarray, axis: int) -> dict[str, float]:
    """Compute gs_0.4_smooth paired-shear bias for a (+g, -g) pair."""
    wp = np.where((gs_p["flags"] == 0) & np.isfinite(gs_p["w"]) & (gs_p["w"] > 0), gs_p["w"], 0.0)
    wm = np.where((gs_m["flags"] == 0) & np.isfinite(gs_m["w"]) & (gs_m["w"] > 0), gs_m["w"], 0.0)
    R11_p = np.where(wp > 0, gs_p["Rw11"] / np.maximum(wp, 1e-30), np.nan)
    R11_m = np.where(wm > 0, gs_m["Rw11"] / np.maximum(wm, 1e-30), np.nan)
    R22_p = np.where(wp > 0, gs_p["Rw22"] / np.maximum(wp, 1e-30), np.nan)
    R22_m = np.where(wm > 0, gs_m["Rw22"] / np.maximum(wm, 1e-30), np.nan)
    res = compute_crn_shear_bias(
        gs_p["e1"], gs_m["e1"], gs_p["e2"], gs_m["e2"],
        R11_p, R11_m, R22_p, R22_m,
        pair_id, g_true=G_TRUE,
        w_p=wp, w_m=wm,
        axis=axis, n_jackknife=20,
    )
    res["det_frac"] = float(0.5 * (np.mean(wp > 0) + np.mean(wm > 0)))
    return res


def run_cell(
    pool: ProcessPoolExecutor,
    n_workers: int,
    pop: dict[str, np.ndarray],
    unit_noise: np.ndarray,
    T_high: np.ndarray,
    e1_high: np.ndarray,
    e2_high: np.ndarray,
    dT_low: np.ndarray,
    de1_low: np.ndarray,
    de2_low: np.ndarray,
    sigma_maps: np.ndarray,
    low_side_mask: np.ndarray | None,
    real_sky: np.ndarray | None,
    sigma_scalar: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Render and measure one `(arm, orient, d_edge)` cell for both mcal_0.707 and gs_0.4_smooth."""
    n_obj = len(pop["hlr"])
    chunk = max(1, (n_obj + n_workers - 1) // n_workers)
    r_tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        lsm = low_side_mask[s0:s1] if (low_side_mask is not None and low_side_mask.ndim == 3) else low_side_mask
        r_tasks.append((
            s0, pop["hlr"][s0:s1], pop["sersic_n"][s0:s1], pop["e1_int"][s0:s1], pop["e2_int"][s0:s1],
            pop["snr"][s0:s1], pop["dx"][s0:s1], pop["dy"][s0:s1],
            T_high[s0:s1], e1_high[s0:s1], e2_high[s0:s1],
            dT_low[s0:s1], de1_low[s0:s1], de2_low[s0:s1],
            lsm, sigma_scalar[s0:s1],
        ))

    clean_imgs = np.empty((4, n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    psfs = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    for s0, im_c, psf_c in pool.map(_render_chunk, r_tasks):
        nc = len(psf_c)
        clean_imgs[:, s0 : s0 + nc] = im_c
        psfs[s0 : s0 + nc] = psf_c

    # Add exact CRN noise (or real sky + noise-replacement uberseg)
    noisy = np.empty_like(clean_imgs)
    if real_sky is not None:
        ub_rng = np.random.default_rng(999111)
        for ai in range(4):
            for i in range(n_obj):
                raw_st = clean_imgs[ai, i].astype(np.float64) + real_sky[i].astype(np.float64)
                noisy[ai, i] = _uberseg_noise_replace(raw_st, float(sigma_scalar[i]), ub_rng).astype(np.float32)
    else:
        # Exact same unit_noise scaled by sigma_maps across all 4 shear arms (CRN!)
        noise_field = (unit_noise * sigma_maps).astype(np.float32)
        for ai in range(4):
            noisy[ai] = clean_imgs[ai] + noise_field

    wgt_maps = (1.0 / np.maximum(sigma_maps * sigma_maps, 1e-12)).astype(np.float32)
    if wgt_maps.ndim == 2:
        wgt_maps = np.broadcast_to(wgt_maps[None, :, :], (n_obj, STAMP_SIZE, STAMP_SIZE)).copy()

    # Run gs_0.4_smooth on all 4 shear arms (fast!)
    gs_arms = [
        _run_genshear(noisy[ai], psfs, pop["dx"], pop["dy"], sigma_scalar, pop["obj_seeds"])
        for ai in range(4)
    ]

    # Run mcal_0.707 on all 4 shear arms in parallel
    mc_arms = []
    for ai in range(4):
        m_tasks = []
        for s0 in range(0, n_obj, chunk):
            s1 = min(n_obj, s0 + chunk)
            m_tasks.append((
                s0, noisy[ai, s0:s1], wgt_maps[s0:s1], psfs[s0:s1],
                pop["dx"][s0:s1], pop["dy"][s0:s1], pop["obj_seeds"][s0:s1],
            ))
        keys = (
            "flags", "e1", "e2", "e1_1p", "e1_1m", "e2_2p", "e2_2m",
            "snr", "snr_1p", "snr_1m", "snr_2p", "snr_2m",
            "Tratio", "Tratio_1p", "Tratio_1m", "Tratio_2p", "Tratio_2m",
        )
        mc_out = {k: (np.ones(n_obj, dtype=np.int32) if k == "flags" else np.full(n_obj, np.nan)) for k in keys}
        for s0, cols in pool.map(_metacal_worker, m_tasks):
            nc = len(cols["flags"])
            for k in keys:
                mc_out[k][s0 : s0 + nc] = cols[k]
        mc_arms.append(mc_out)

    pid = pop["pair_id"]
    out: dict[str, dict[str, float]] = {}
    for ename, arms, cal_fn in (
        ("gs_0.4_smooth", gs_arms, _calibrate_gs_pair),
        ("mcal_0.707", mc_arms, _calibrate_mcal_pair),
    ):
        r1 = cal_fn(arms[0], arms[1], pid, axis=1)
        r2 = cal_fn(arms[2], arms[3], pid, axis=2)
        out[ename] = {
            "m1": r1["m"], "m1_err": r1["m_err"],
            "m2": r2["m"], "m2_err": r2["m_err"],
            "c1": 0.5 * (r1["c1"] + r2["c1"]),
            "c1_err": float(0.5 * np.sqrt(r1["c1_err"] ** 2 + r2["c1_err"] ** 2)),
            "c2": 0.5 * (r1["c2"] + r2["c2"]),
            "c2_err": float(0.5 * np.sqrt(r1["c2_err"] ** 2 + r2["c2_err"] ** 2)),
            "mean_R1": r1["mean_R"],
            "mean_R2": r2["mean_R"],
            "det_frac": 0.5 * (r1["det_frac"] + r2["det_frac"]),
            "n_pairs": int(r1["n_pairs"]),
            "_jk_m1": r1["jk_m"],
            "_jk_m2": r2["jk_m"],
            "_jk_c1": [0.5 * (a + b) for a, b in zip(r1["jk_c1"], r2["jk_c1"])],
            "_jk_c2": [0.5 * (a + b) for a, b in zip(r1["jk_c2"], r2["jk_c2"])],
        }
    return out


def _paired_jk_se(jk_a: list[float], jk_b: list[float]) -> float:
    d = np.asarray(jk_a, dtype=np.float64) - np.asarray(jk_b, dtype=np.float64)
    fin = d[np.isfinite(d)]
    if len(fin) < 2:
        return np.nan
    return float(np.sqrt((len(fin) - 1.0) / len(fin) * np.sum((fin - np.mean(fin)) ** 2)))


def _attach_paired_deltas(cell: dict, ref: dict) -> None:
    for en in ("mcal_0.707", "gs_0.4_smooth"):
        c, r = cell[en], ref[en]
        c["dm1"] = float(c["m1"] - r["m1"])
        c["dm2"] = float(c["m2"] - r["m2"])
        c["de1"] = float(c["c1"] - r["c1"])
        c["de2"] = float(c["c2"] - r["c2"])
        c["dm1_err"] = _paired_jk_se(c["_jk_m1"], r["_jk_m1"])
        c["dm2_err"] = _paired_jk_se(c["_jk_m2"], r["_jk_m2"])
        c["de1_err"] = _paired_jk_se(c["_jk_c1"], r["_jk_c1"])
        c["de2_err"] = _paired_jk_se(c["_jk_c2"], r["_jk_c2"])


def main() -> None:
    t0 = time.time()
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "32"))
    stage1 = json.loads(STAGE1_JSON.read_text())
    stamps_npz = np.load(STAGE1_STAMPS)

    # Calibrate empirical 5->4 PSF jump amplitudes from Stage 1 real UNIONS exposures
    cal = stage1["exp_psf_jump_calibration"]
    sig_dT_5to4 = float(cal["implied_5to4_rms_dT_over_T"])
    sig_de1_5to4 = float(cal["implied_5to4_rms_de1"])
    sig_de2_5to4 = float(cal["implied_5to4_rms_de2"])
    log(
        f"Loaded Stage 1 empirical 5->4 PSF jump RMS: "
        f"dT/T={100*sig_dT_5to4:.2f}%, de1={sig_de1_5to4:.4f}, de2={sig_de2_5to4:.4f}"
    )

    pop = sample_dr1_population(N_PAIRS, seed=20261216)
    n_obj = len(pop["hlr"])
    rng = np.random.default_rng(20261217)
    # Fixed unit Gaussian noise bank (shared across all synthetic arms/distances for exact CRN!)
    unit_noise = rng.standard_normal((n_obj, STAMP_SIZE, STAMP_SIZE)).astype(np.float32)

    # Fiducial MegaCam coadd PSF (median UNIONS seeing FWHM=0.70" -> T=0.177 arcsec^2)
    T_fid = np.full(n_obj, 0.177, dtype=np.float64)
    e1_fid = np.full(n_obj, 0.015, dtype=np.float64)
    e2_fid = np.full(n_obj, -0.010, dtype=np.float64)
    zeros = np.zeros(n_obj, dtype=np.float64)
    sig_one = np.ones(n_obj, dtype=np.float64)
    sig_map_unif = np.ones((STAMP_SIZE, STAMP_SIZE), dtype=np.float64)

    # Random-sign empirical 5->4 PSF jump (same draw per 90-deg pair so pair CRN holds!)
    dT_rand = np.repeat(rng.normal(0.0, sig_dT_5to4, size=N_PAIRS), 2)
    de1_rand = np.repeat(rng.normal(0.0, sig_de1_5to4, size=N_PAIRS), 2)
    de2_rand = np.repeat(rng.normal(0.0, sig_de2_5to4, size=N_PAIRS), 2)
    # Coherent +1-sigma stress-test PSF jump
    dT_coh = np.full(n_obj, +sig_dT_5to4, dtype=np.float64)
    de1_coh = np.full(n_obj, +sig_de1_5to4, dtype=np.float64)
    de2_coh = np.full(n_obj, 0.0, dtype=np.float64)

    results: dict[str, object] = {
        "n_pairs": N_PAIRS,
        "g_true": G_TRUE,
        "synth_dists_arcsec": list(SYNTH_DISTS),
        "real_dists_arcsec": list(REAL_DISTS),
        "psf_jump_rms_5to4": {
            "dT_over_T": sig_dT_5to4,
            "de1": sig_de1_5to4,
            "de2": sig_de2_5to4,
        },
        "arms": {},
    }

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        # 0. Uniform baseline control (d_edge = inf)
        log("Running uniform baseline control (d_edge = inf)...")
        base = run_cell(
            pool, n_workers, pop, unit_noise,
            T_fid, e1_fid, e2_fid, zeros, zeros, zeros,
            sig_map_unif, None, None, sig_one,
        )
        results["baseline_uniform"] = base
        for en in ("mcal_0.707", "gs_0.4_smooth"):
            b = base[en]
            log(f"  Uniform {en}: m1={100*b['m1']:+.3f}±{100*b['m1_err']:.3f}%, m2={100*b['m2']:+.3f}±{100*b['m2_err']:.3f}%, c1={1e4*b['c1']:+.2f}e-4, c2={1e4*b['c2']:+.2f}e-4")

        # 1-4. Synthetic controlled arms
        synth_specs = (
            ("pure_noise_5to4", 5, 4, zeros, zeros, zeros, ("vertical", "horizontal")),
            ("pure_noise_5to3", 5, 3, zeros, zeros, zeros, ("vertical", "horizontal")),
            ("pure_psf_5to4_rand", 5, 5, dT_rand, de1_rand, de2_rand, ("vertical", "horizontal")),
            ("pure_psf_5to4_coh", 5, 5, dT_coh, de1_coh, de2_coh, ("vertical", "horizontal")),
        )
        for arm_name, nh, nl, dT_a, de1_a, de2_a, orients in synth_specs:
            results["arms"][arm_name] = {}
            for orient in orients:
                results["arms"][arm_name][orient] = {}
                for d_arc in SYNTH_DISTS:
                    smap, lmask = synthesize_stepped_weight_stamp(
                        STAMP_SIZE, d_arc, orient, nexp_high=nh, nexp_low=nl,
                        pixel_scale_arcsec=PX_SCALE, sigma_high=1.0,
                    )
                    # Effective scalar sigma for genshear (central 11x11 RMS)
                    h = STAMP_SIZE // 2
                    sig_eff = float(np.sqrt(np.mean(smap[h - 5 : h + 6, h - 5 : h + 6] ** 2)))
                    cell = run_cell(
                        pool, n_workers, pop, unit_noise,
                        T_fid, e1_fid, e2_fid, dT_a, de1_a, de2_a,
                        smap, lmask, None, np.full(n_obj, sig_eff, dtype=np.float64),
                    )
                    _attach_paired_deltas(cell, base)
                    results["arms"][arm_name][orient][f"{d_arc:.1f}"] = cell
                c0_m = results["arms"][arm_name][orient]["0.0"]["mcal_0.707"]
                c0_g = results["arms"][arm_name][orient]["0.0"]["gs_0.4_smooth"]
                log(
                    f"  {arm_name}/{orient} @ d=0\": "
                    f"mcal dm1={100*c0_m['dm1']:+.3f}±{100*c0_m['dm1_err']:.3f}%, de1={1e4*c0_m['de1']:+.2f}±{1e4*c0_m['de1_err']:.2f}e-4 | "
                    f"gs dm1={100*c0_g['dm1']:+.3f}±{100*c0_g['dm1_err']:.3f}%, de1={1e4*c0_g['de1']:+.2f}±{1e4*c0_g['de1_err']:.2f}e-4"
                )

        # 5. Combined real-tile weight-map + real-sky + empirical PSF step arm
        log("Running combined_real_tile arm on real UNIONS 24-tile edge stamps...")
        results["arms"]["combined_real_tile"] = {}
        tile_iq = stamps_npz["tile_iqfinal"].astype(np.float64)
        for orient in ("vertical", "horizontal"):
            results["arms"]["combined_real_tile"][orient] = {}
            # Use d=8.0" real-tile stamps as the far-from-edge real-sky reference
            for d_arc in REAL_DISTS:
                key = f"{orient}_d{d_arc:.1f}"
                sky_bank = stamps_npz[f"sky_{key}"]
                wgt_bank = stamps_npz[f"wgt_{key}"]
                tid_bank = stamps_npz[f"tid_{key}"]
                # Assign each CRN pair to one real-tile edge stamp (exact pair-matched real sky!)
                idx_p = np.arange(N_PAIRS) % len(sky_bank)
                idx_obj = np.repeat(idx_p, 2)
                r_sky = sky_bank[idx_obj, :STAMP_SIZE, :STAMP_SIZE]
                r_wgt = wgt_bank[idx_obj, :STAMP_SIZE, :STAMP_SIZE]
                r_tid = tid_bank[idx_obj]
                # Per-pixel sigma from real UNIONS weight map (1/sqrt(w))
                r_smap = (1.0 / np.sqrt(np.maximum(r_wgt, 1e-12))).astype(np.float64)
                h = STAMP_SIZE // 2
                r_sig_sc = np.sqrt(np.mean(r_smap[:, h - 5 : h + 6, h - 5 : h + 6] ** 2, axis=(1, 2)))
                # Low-weight side mask for empirical PSF discontinuity across the actual real weight step
                w_cen = np.median(r_wgt[:, h - 2 : h + 3, h - 2 : h + 3], axis=(1, 2))[:, None, None]
                r_low_mask = r_wgt < (0.90 * w_cen)
                # Tile-matched seeing T_PSF
                T_tile = 2.0 * (tile_iq[r_tid] / 2.35482) ** 2

                cell = run_cell(
                    pool, n_workers, pop, unit_noise,
                    T_tile, e1_fid, e2_fid, dT_rand, de1_rand, de2_rand,
                    r_smap, r_low_mask, r_sky, r_sig_sc,
                )
                results["arms"]["combined_real_tile"][orient][f"{d_arc:.1f}"] = cell

            # Compute deltas relative to d=8.0" (far-from-edge real-tile baseline!)
            ref8 = results["arms"]["combined_real_tile"][orient]["8.0"]
            for d_arc in REAL_DISTS:
                _attach_paired_deltas(results["arms"]["combined_real_tile"][orient][f"{d_arc:.1f}"], ref8)
            c0_m = results["arms"]["combined_real_tile"][orient]["0.0"]["mcal_0.707"]
            c0_g = results["arms"]["combined_real_tile"][orient]["0.0"]["gs_0.4_smooth"]
            log(
                f"  combined_real_tile/{orient} @ d=0\" vs 8\": "
                f"mcal dm1={100*c0_m['dm1']:+.3f}%, de1={1e4*c0_m['de1']:+.2f}e-4 | "
                f"gs dm1={100*c0_g['dm1']:+.3f}%, de1={1e4*c0_g['de1']:+.2f}e-4"
            )

    # Footprint-weighted projections using Stage 1's exact disjoint nearest-edge histograms!
    h_edges = np.asarray(stage1["footprint_hist_edges_arcsec"], dtype=np.float64)
    h_vdom = np.asarray(stage1["footprint_hist_vert_dom"], dtype=np.float64)
    h_hdom = np.asarray(stage1["footprint_hist_horiz_dom"], dtype=np.float64)

    projections: dict[str, dict[str, dict[str, object]]] = {}
    for arm_name, arm_dict in results["arms"].items():
        d_list = REAL_DISTS if arm_name == "combined_real_tile" else SYNTH_DISTS
        projections[arm_name] = {}
        for en in ("mcal_0.707", "gs_0.4_smooth"):
            v_cells = [arm_dict["vertical"][f"{d:.1f}"][en] for d in d_list]
            h_cells = [arm_dict["horizontal"][f"{d:.1f}"][en] for d in d_list]
            proj = project_bias_over_footprint(
                estimator=en,
                arm=arm_name,
                d_grid_arcsec=d_list,
                de1_vert=[c["de1"] for c in v_cells],
                de1_vert_se=[c["de1_err"] for c in v_cells],
                de1_horiz=[c["de1"] for c in h_cells],
                de1_horiz_se=[c["de1_err"] for c in h_cells],
                de2_vert=[c["de2"] for c in v_cells],
                de2_vert_se=[c["de2_err"] for c in v_cells],
                de2_horiz=[c["de2"] for c in h_cells],
                de2_horiz_se=[c["de2_err"] for c in h_cells],
                dm1_vert=[c["dm1"] for c in v_cells],
                dm1_vert_se=[c["dm1_err"] for c in v_cells],
                dm1_horiz=[c["dm1"] for c in h_cells],
                dm1_horiz_se=[c["dm1_err"] for c in h_cells],
                dm2_vert=[c["dm2"] for c in v_cells],
                dm2_vert_se=[c["dm2_err"] for c in v_cells],
                dm2_horiz=[c["dm2"] for c in h_cells],
                dm2_horiz_se=[c["dm2_err"] for c in h_cells],
                hist_edges_arcsec=h_edges,
                hist_vert=h_vdom,
                hist_horiz=h_hdom,
            )
            projections[arm_name][en] = {
                "mean_de1": proj.mean_de1, "se_de1": proj.se_de1,
                "mean_de2": proj.mean_de2, "se_de2": proj.se_de2,
                "mean_dm1": proj.mean_dm1, "se_dm1": proj.se_dm1,
                "mean_dm2": proj.mean_dm2, "se_dm2": proj.se_dm2,
                "mean_dm_iso": proj.mean_dm_iso, "se_dm_iso": proj.se_dm_iso,
                "frac_within_5arcsec": proj.frac_within_5arcsec,
                "exceeds_0p1pct": proj.exceeds_0p1pct,
                "is_clean_null_0p05pct": proj.is_clean_null_0p05pct,
            }
            log(
                f"FOOTPRINT PROJ [{arm_name} | {en}]: "
                f"<dm1>={100*proj.mean_dm1:+.4f}±{100*proj.se_dm1:.4f}%, "
                f"<dm2>={100*proj.mean_dm2:+.4f}±{100*proj.se_dm2:.4f}%, "
                f"<de1>={1e4*proj.mean_de1:+.2f}±{1e4*proj.se_de1:.2f}e-4, "
                f"exceeds_0.1%={proj.exceeds_0p1pct}, clean_null_0.05%={proj.is_clean_null_0p05pct}"
            )

    # Strip private _jk_* vectors before writing compact JSON
    for en in ("mcal_0.707", "gs_0.4_smooth"):
        for k in list(results["baseline_uniform"][en].keys()):
            if k.startswith("_jk_"):
                del results["baseline_uniform"][en][k]
    for arm_dict in results["arms"].values():
        for orient_dict in arm_dict.values():
            for cell in orient_dict.values():
                for en in ("mcal_0.707", "gs_0.4_smooth"):
                    for k in list(cell[en].keys()):
                        if k.startswith("_jk_"):
                            del cell[en][k]

    results["footprint_projections"] = projections
    results["elapsed_s"] = float(time.time() - t0)
    out_json = DELTA_DIR / "burst15_nexp_shear_sims.json"
    out_json.write_text(json.dumps(results, indent=2))
    log(f"Done in {results['elapsed_s']:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
