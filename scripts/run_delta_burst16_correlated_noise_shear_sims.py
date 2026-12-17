#!/usr/bin/env python3
"""Curiosity Delta Burst 16 — Stage 2: Controlled 90°-CRN Euclid-DR1 Mock Shear
Forensics Across White Noise, SWarp Lanczos-3 Correlated Noise, WCS Distortion Shear,
Correlated vs White Metacal Fix-Noise, and Real Empty UNIONS Sky (`gs_0.4_smooth` vs
`mcal_0.707`).

Tests 10 controlled physical arms using strictly Euclid DR1 S1-S4 galaxy morphology
(`burst9_dr1_empirical_samples.npz` — ZERO Euclid Q1!), 90-degree CRN paired-shear
cancellation on BOTH axes (`+g1/-g1`, `+g2/-g2`), and DES Y3/Y6 noise-replacement
uberseg (Pruned #10):

  1. `white_ref`: Pure white Gaussian noise (`sigma_pix = 1.0`, diagonal WCS).
  2. `lanczos_emp_pixvar`: Empirical 24-tile mean real UNIONS Lanczos-3 `P_noise(kx, ky)`
     at identical single-pixel variance (`sigma_pix = 1.0`, passed `sigma = 1.0`).
  3. `lanczos_iso_pixvar`: Purely isotropic azimuthally-averaged real UNIONS Lanczos-3
     `P_noise(k)` at identical single-pixel variance (`sigma_pix = 1.0`).
  4. `lanczos_emp_apervar_scaled`: Empirical Lanczos-3 noise rescaled to matched
     large-aperture / effective variance (`sigma_pix = 1/sqrt(r_eff)`, passed `sigma = 1.0`).
  5. `lanczos_emp_sigma_eff`: Empirical Lanczos-3 noise (`sigma_pix = 1.0`), passing the
     exact effective low-k noise `sigma_eff = sqrt(r_eff)` to estimators (practical fix test).
  6. `lanczos_aniso_worst`: Worst-case anisotropic real UNIONS tile `P_noise(kx, ky)` from Stage 1.
  7. `lanczos_aniso_stress`: Synthetic `e_noise_1 = +0.10` directional-anisotropy stress test
     to calibrate exact linear susceptibility `d(dm1-dm2)/d(e_noise)` and `d(de1)/d(e_noise)`.
  8. `lanczos_wcs_distorted`: Empirical Lanczos-3 noise + MegaCam outer-corner optical
     distortion WCS Jacobian shear (`g1_wcs = +0.015, g2_wcs = +0.010`), testing whether
     `genshear`'s pixel-grid 90-deg noise symmetrization breaks under non-conformal WCS!
  9. `lanczos_mcal_corr_fixnoise`: Empirical Lanczos-3 noise with `mcal_0.707` using
     `P_noise(kx, ky)`-matched correlated `fixnoise` (`use_noise_image=True`) vs white `fixnoise`.
 10. `real_empty_sky_pixvar`: Actual harvested real UNIONS empty sky stamps (24 tiles),
     normalized to exact single-pixel variance `sigma_pix = 1.0` (captures non-Gaussian /
     unresolved-background tails beyond Gaussian `P_noise(k)`).
 11. `real_empty_sky_wgtvar`: Actual harvested real UNIONS empty sky stamps normalized by
     their local SWarp weight-map `sigma_wgt = 1/sqrt(w)` (tests production weight-map scaling).

HARD BLINDING WALL: Strictly injected mocks + source-free real-sky background stamps ONLY.
ZERO real UNIONS galaxy shear (`e1`, `e2`) is ever loaded, computed, or plotted.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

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
)
from narcissus.images.psf.coadd_correlated_noise_forensics import (
    compute_paired_diff_and_fom,
    measure_2d_noise_power_and_acf,
    synthesize_correlated_noise_batch,
)

DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
BURST9_NPZ = DELTA_DIR / "burst9_dr1_empirical_samples.npz"
STAGE1_JSON = DELTA_DIR / "burst16_sky_noise_census.json"
STAGE1_NPZ = DELTA_DIR / "burst16_real_empty_sky_stamps.npz"

STAMP_SIZE = 63
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PX_SCALE = MEGAMCAM_PIXEL_SCALE_ARCSEC
G_TRUE = 0.02
N_PAIRS = 2000  # 2000 90-deg CRN pairs = 4000 galaxies per (+g/-g) arm!


def log(msg: str) -> None:
    print(f"[Burst 16 Stage 2] {msg}", flush=True)


def _uberseg_noise_replace(
    img: np.ndarray,
    sigma_sky: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """DES Y3/Y6 noise-replacement uberseg (Pruned #10: never hard-mask genshear)."""
    ny, nx = img.shape
    border = np.concatenate([
        img[:3, :].ravel(), img[-3:, :].ravel(), img[3:-3, :3].ravel(), img[3:-3, -3:].ravel()
    ])
    sub = img - float(np.median(border))
    sm = ndimage.gaussian_filter(sub, sigma=1.5)
    sm_sig = sigma_sky / (2.0 * np.sqrt(np.pi) * 1.5)
    det = sm > (3.5 * sm_sig)
    labeled, n_seg = ndimage.label(det, structure=np.ones((3, 3), dtype=int))
    if n_seg <= 1:
        return sub
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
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
    hlrs, ns, es, snrs, bins = [], [], [], [], []
    per_bin = n_pairs // 4
    for bi, bname in enumerate(("S1", "S2", "S3", "S4")):
        k = per_bin if bi < 3 else (n_pairs - 3 * per_bin)
        h = d[f"dr1_{bname}_hlr"].astype(np.float64)
        n = d[f"dr1_{bname}_n"].astype(np.float64)
        e = d[f"dr1_{bname}_e"].astype(np.float64)
        s = d[f"dr1_{bname}_snr"].astype(np.float64)
        ok = (
            np.isfinite(h) & np.isfinite(n) & np.isfinite(e) & np.isfinite(s)
            & (h > 0.08) & (h < 2.0) & (s > 10.0) & (s < 200.0)
        )
        idx = rng.integers(0, int(np.sum(ok)), size=k)
        hlrs.append(h[ok][idx])
        ns.append(np.clip(n[ok][idx], 0.5, 4.0))
        es.append(np.clip(e[ok][idx], 0.0, 0.70))
        snrs.append(s[ok][idx])
        bins.append(np.full(k, bi, dtype=np.int32))

    hlr_p = np.concatenate(hlrs)
    n_p = np.concatenate(ns)
    e_p = np.concatenate(es)
    snr_p = np.concatenate(snrs)
    bin_p = np.concatenate(bins)
    phi_p = rng.uniform(0.0, np.pi, size=n_pairs)
    dx_p = rng.uniform(-0.5, 0.5, size=n_pairs)
    dy_p = rng.uniform(-0.5, 0.5, size=n_pairs)

    # Expand into 90-degree rotated pairs (2 * n_pairs objects)
    hlr = np.repeat(hlr_p, 2)
    sersic_n = np.repeat(n_p, 2)
    e_mag = np.repeat(e_p, 2)
    snr = np.repeat(snr_p, 2)
    tomo_bin = np.repeat(bin_p, 2)
    phi = np.empty(2 * n_pairs, dtype=np.float64)
    phi[0::2] = phi_p
    phi[1::2] = phi_p + 0.5 * np.pi
    dx = np.repeat(dx_p, 2)
    dy = np.repeat(dy_p, 2)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int64), 2)
    obj_seeds = rng.integers(1, 2**31 - 1, size=2 * n_pairs, dtype=np.int64)

    # Realistic UNIONS MegaCam PSF distribution (FWHM ~ 0.70", e_rms ~ 0.03)
    fwhm_p = np.clip(rng.normal(0.70, 0.06, size=n_pairs), 0.55, 0.90)
    psf_e1_p = rng.normal(0.0, 0.025, size=n_pairs)
    psf_e2_p = rng.normal(0.0, 0.025, size=n_pairs)

    return {
        "hlr": hlr,
        "sersic_n": sersic_n,
        "e1_int": e_mag * np.cos(2.0 * phi),
        "e2_int": e_mag * np.sin(2.0 * phi),
        "snr": snr,
        "tomo_bin": tomo_bin,
        "dx": dx,
        "dy": dy,
        "pair_id": pair_id,
        "obj_seeds": obj_seeds,
        "psf_fwhm": np.repeat(fwhm_p, 2),
        "psf_e1": np.repeat(psf_e1_p, 2),
        "psf_e2": np.repeat(psf_e2_p, 2),
    }


def _make_wcs_jacobian(g1_wcs: float, g2_wcs: float, scale: float = PX_SCALE) -> np.ndarray:
    """2x2 Jacobian mapping pixel (dx, dy) -> sky (u, v) with shear (g1_wcs, g2_wcs)."""
    norm = float(np.sqrt(max(1.0 - g1_wcs * g1_wcs - g2_wcs * g2_wcs, 1e-6)))
    dudx = scale * (1.0 + g1_wcs) / norm
    dudy = scale * g2_wcs / norm
    dvdx = scale * g2_wcs / norm
    dvdy = scale * (1.0 - g1_wcs) / norm
    return np.array([[dudx, dudy], [dvdx, dvdy]], dtype=np.float64)


def _render_chunk(args: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    """Render 4 shear-arm noiseless galaxy stamps + PSF stamps for a chunk."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, hlr, sersic_n, e1_int, e2_int, snr, dx, dy, psf_fwhm, psf_e1, psf_e2, jac_2x2 = args
    n_c = len(hlr)
    g_arms = ((G_TRUE, 0.0), (-G_TRUE, 0.0), (0.0, G_TRUE), (0.0, -G_TRUE))
    imgs = np.empty((4, n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    psfs = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)

    wcs = galsim.JacobianWCS(
        dudx=float(jac_2x2[0, 0]),
        dudy=float(jac_2x2[0, 1]),
        dvdx=float(jac_2x2[1, 0]),
        dvdy=float(jac_2x2[1, 1]),
    )

    for i in range(n_c):
        psf = galsim.Moffat(beta=3.5, fwhm=float(psf_fwhm[i])).shear(
            g1=float(psf_e1[i]), g2=float(psf_e2[i])
        )
        p_im = psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, wcs=wcs).array
        psfs[i] = (p_im / float(np.sum(p_im))).astype(np.float32)

        gal0 = galsim.Sersic(n=float(sersic_n[i]), half_light_radius=float(hlr[i])).shear(
            g1=float(e1_int[i]), g2=float(e2_int[i])
        )
        # Pixel offset converted to sky offset via J
        du_off = float(jac_2x2[0, 0] * dx[i] + jac_2x2[0, 1] * dy[i])
        dv_off = float(jac_2x2[1, 0] * dx[i] + jac_2x2[1, 1] * dy[i])

        ref_im = galsim.Convolve(gal0, psf).shift(du_off, dv_off).drawImage(
            nx=STAMP_SIZE, ny=STAMP_SIZE, wcs=wcs
        ).array
        norm_snr = float(np.sqrt(np.sum(ref_im * ref_im)))  # sigma_ref = 1.0
        flux = float(snr[i]) / max(norm_snr, 1e-9)

        for ai, (g1_s, g2_s) in enumerate(g_arms):
            g_sh = gal0.withFlux(flux).shear(g1=g1_s, g2=g2_s).shift(du_off, dv_off)
            im = galsim.Convolve(g_sh, psf).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, wcs=wcs).array
            imgs[ai, i] = im.astype(np.float32)

    return s0, imgs, psfs


def _metacal_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix GaussFit Metacal with white or correlated fixnoise."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs, psfs, dx, dy, obj_seeds, sigma_passed, jac_2x2, noise_imgs = args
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
    use_noise_img = noise_imgs is not None
    boot = ngmix.metacal.MetacalBootstrapper(
        runner=runner,
        psf_runner=psf_runner,
        rng=rng,
        psf="gauss",
        types=["noshear", "1p", "1m", "2p", "2m"],
        step=0.01,
        fixnoise=True,
        use_noise_image=use_noise_img,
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

    # ngmix convention matching GalSim (u = x/col, v = y/row):
    # dudrow=dudy, dudcol=dudx, dvdrow=dvdy, dvdcol=dvdx (preserves +g1, +g2 signs).
    dudx, dudy = float(jac_2x2[0, 0]), float(jac_2x2[0, 1])
    dvdx, dvdy = float(jac_2x2[1, 0]), float(jac_2x2[1, 1])
    p_jac = ngmix.Jacobian(row=cen_p, col=cen_p, dudrow=dudy, dudcol=dudx, dvdrow=dvdy, dvdcol=dvdx)

    for i in range(n_c):
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        im = imgs[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        wgt = np.full_like(im, 1.0 / (float(sigma_passed[i]) ** 2))
        jac = ngmix.Jacobian(
            row=cen_m + float(dy[i]), col=cen_m + float(dx[i]),
            dudrow=dudy, dudcol=dudx, dvdrow=dvdy, dvdcol=dvdx,
        )
        psf_obs = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
        n_im = (
            noise_imgs[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
            if use_noise_img else None
        )
        obs = ngmix.Observation(image=im, weight=wgt, noise=n_im, jacobian=jac, psf=psf_obs)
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


def _run_genshear(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    sigma_sky: np.ndarray,
    obj_seeds: np.ndarray,
    jac_2x2: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run gs_0.4_smooth (genshear Moments) matching River 1 Wave 9-10 & Burst 15."""
    n_obj = len(imgs)
    half = (STAMP_SIZE - 1) / 2.0
    jacs = np.broadcast_to(jac_2x2[None, :, :], (n_obj, 2, 2)).copy()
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


def _compute_sigma_e_and_fom(
    e1: np.ndarray,
    e2: np.ndarray,
    w: np.ndarray,
    mean_R1: float,
    mean_R2: float,
) -> tuple[float, float, float]:
    """Compute weighted per-component shape-noise `sigma_e`, effective `det_frac`, and `fom_per_pair`."""
    ok = np.isfinite(e1) & np.isfinite(e2) & np.isfinite(w) & (w > 0.0)
    n_tot = len(w)
    if np.sum(ok) < 10 or not (np.isfinite(mean_R1) and np.isfinite(mean_R2) and abs(mean_R1) > 1e-6 and abs(mean_R2) > 1e-6):
        return float("nan"), 0.0, 0.0
    ww = w[ok]
    g1 = e1[ok] / mean_R1
    g2 = e2[ok] / mean_R2
    w_sum = float(np.sum(ww))
    w2_sum = float(np.sum(ww * ww))
    m1 = float(np.sum(ww * g1) / w_sum)
    m2 = float(np.sum(ww * g2) / w_sum)
    # Exact weighted variance of the mean shear estimator per object:
    # Var(g_hat) = sum(w^2 (g - m)^2) / (sum w)^2 -> FoM_per_obj = 1 / (N * Var(g_hat))
    var_hat_1 = float(np.sum((ww ** 2) * ((g1 - m1) ** 2)) / (w_sum ** 2))
    var_hat_2 = float(np.sum((ww ** 2) * ((g2 - m2) ** 2)) / (w_sum ** 2))
    var_hat_avg = 0.5 * (var_hat_1 + var_hat_2)
    fom_per_obj = float(1.0 / max(n_tot * var_hat_avg, 1e-30))
    n_eff = float((w_sum ** 2) / max(w2_sum, 1e-30))
    sigma_e = float(np.sqrt(max(n_eff * var_hat_avg, 1e-30)))
    det_frac = float(np.mean(ok))
    return sigma_e, det_frac, 2.0 * fom_per_obj  # per CRN pair (2 objects)


def _summarize_mcal_4arms(mc_arms: list[dict], pair_id: np.ndarray) -> dict[str, Any]:
    """Summarize 4 shear arms (+g1, -g1, +g2, -g2) for mcal_0.707."""
    def _sel(mc: dict, suffix: str = "") -> np.ndarray:
        snr = mc[f"snr{suffix}"]
        tr = mc[f"Tratio{suffix}"]
        return (mc["flags"] == 0) & np.isfinite(snr) & np.isfinite(tr) & (snr > 10.0) & (tr > 0.707)

    def _pair_cal(mc_p: dict, mc_m: dict, axis: int) -> dict[str, Any]:
        sp, sm = _sel(mc_p), _sel(mc_m)
        R11_p = (mc_p["e1_1p"] - mc_p["e1_1m"]) / 0.02
        R11_m = (mc_m["e1_1p"] - mc_m["e1_1m"]) / 0.02
        R22_p = (mc_p["e2_2p"] - mc_p["e2_2m"]) / 0.02
        R22_m = (mc_m["e2_2p"] - mc_m["e2_2m"]) / 0.02

        def _rsel(mc: dict) -> tuple[float, float]:
            s1p, s1m = _sel(mc, "_1p"), _sel(mc, "_1m")
            s2p, s2m = _sel(mc, "_2p"), _sel(mc, "_2m")
            r1 = (float(np.mean(mc["e1"][s1p])) - float(np.mean(mc["e1"][s1m]))) / 0.02 if (np.any(s1p) and np.any(s1m)) else 0.0
            r2 = (float(np.mean(mc["e2"][s2p])) - float(np.mean(mc["e2"][s2m]))) / 0.02 if (np.any(s2p) and np.any(s2m)) else 0.0
            return r1, r2

        rs1_p, rs2_p = _rsel(mc_p)
        rs1_m, rs2_m = _rsel(mc_m)
        return compute_crn_shear_bias(
            mc_p["e1"], mc_m["e1"], mc_p["e2"], mc_m["e2"],
            R11_p + rs1_p, R11_m + rs1_m, R22_p + rs2_p, R22_m + rs2_m,
            pair_id, g_true=G_TRUE,
            w_p=sp.astype(np.float64), w_m=sm.astype(np.float64),
            axis=axis, n_jackknife=20,
        )

    r1 = _pair_cal(mc_arms[0], mc_arms[1], axis=1)
    r2 = _pair_cal(mc_arms[2], mc_arms[3], axis=2)
    se_l, df_l, fom_l = [], [], []
    for mc in mc_arms:
        w = _sel(mc).astype(np.float64)
        se, df, fom = _compute_sigma_e_and_fom(mc["e1"], mc["e2"], w, r1["mean_R"], r2["mean_R"])
        se_l.append(se)
        df_l.append(df)
        fom_l.append(fom)

    return {
        "m1": float(r1["m"]), "m1_err": float(r1["m_err"]),
        "m2": float(r2["m"]), "m2_err": float(r2["m_err"]),
        "c1": float(0.5 * (r1["c1"] + r2["c1"])), "c1_err": float(0.5 * np.hypot(r1["c1_err"], r2["c1_err"])),
        "c2": float(0.5 * (r1["c2"] + r2["c2"])), "c2_err": float(0.5 * np.hypot(r1["c2_err"], r2["c2_err"])),
        "mean_R1": float(r1["mean_R"]), "mean_R2": float(r2["mean_R"]),
        "sigma_e": float(np.mean(se_l)),
        "det_frac": float(np.mean(df_l)),
        "fom_per_pair": float(np.mean(fom_l)),
        "jk_m1": r1["jk_m"], "jk_m2": r2["jk_m"],
        "jk_c1": [0.5 * (a + b) for a, b in zip(r1["jk_c1"], r2["jk_c1"])],
        "jk_c2": [0.5 * (a + b) for a, b in zip(r1["jk_c2"], r2["jk_c2"])],
    }


def _summarize_gs_4arms(gs_arms: list[dict], pair_id: np.ndarray) -> dict[str, Any]:
    """Summarize 4 shear arms (+g1, -g1, +g2, -g2) for gs_0.4_smooth."""
    def _pair_cal(gs_p: dict, gs_m: dict, axis: int) -> dict[str, Any]:
        wp = np.where((gs_p["flags"] == 0) & np.isfinite(gs_p["w"]) & (gs_p["w"] > 0), gs_p["w"], 0.0)
        wm = np.where((gs_m["flags"] == 0) & np.isfinite(gs_m["w"]) & (gs_m["w"] > 0), gs_m["w"], 0.0)
        R11_p = np.where(wp > 0, gs_p["Rw11"] / np.maximum(wp, 1e-30), np.nan)
        R11_m = np.where(wm > 0, gs_m["Rw11"] / np.maximum(wm, 1e-30), np.nan)
        R22_p = np.where(wp > 0, gs_p["Rw22"] / np.maximum(wp, 1e-30), np.nan)
        R22_m = np.where(wm > 0, gs_m["Rw22"] / np.maximum(wm, 1e-30), np.nan)
        return compute_crn_shear_bias(
            gs_p["e1"], gs_m["e1"], gs_p["e2"], gs_m["e2"],
            R11_p, R11_m, R22_p, R22_m,
            pair_id, g_true=G_TRUE,
            w_p=wp, w_m=wm,
            axis=axis, n_jackknife=20,
        )

    r1 = _pair_cal(gs_arms[0], gs_arms[1], axis=1)
    r2 = _pair_cal(gs_arms[2], gs_arms[3], axis=2)
    se_l, df_l, fom_l = [], [], []
    for gs in gs_arms:
        w = np.where((gs["flags"] == 0) & np.isfinite(gs["w"]) & (gs["w"] > 0), gs["w"], 0.0)
        se, df, fom = _compute_sigma_e_and_fom(gs["e1"], gs["e2"], w, r1["mean_R"], r2["mean_R"])
        se_l.append(se)
        df_l.append(df)
        fom_l.append(fom)

    return {
        "m1": float(r1["m"]), "m1_err": float(r1["m_err"]),
        "m2": float(r2["m"]), "m2_err": float(r2["m_err"]),
        "c1": float(0.5 * (r1["c1"] + r2["c1"])), "c1_err": float(0.5 * np.hypot(r1["c1_err"], r2["c1_err"])),
        "c2": float(0.5 * (r1["c2"] + r2["c2"])), "c2_err": float(0.5 * np.hypot(r1["c2_err"], r2["c2_err"])),
        "mean_R1": float(r1["mean_R"]), "mean_R2": float(r2["mean_R"]),
        "sigma_e": float(np.mean(se_l)),
        "det_frac": float(np.mean(df_l)),
        "fom_per_pair": float(np.mean(fom_l)),
        "jk_m1": r1["jk_m"], "jk_m2": r2["jk_m"],
        "jk_c1": [0.5 * (a + b) for a, b in zip(r1["jk_c1"], r2["jk_c1"])],
        "jk_c2": [0.5 * (a + b) for a, b in zip(r1["jk_c2"], r2["jk_c2"])],
    }


def _evaluate_arm(
    arm_name: str,
    pool: ProcessPoolExecutor,
    n_workers: int,
    pop: dict[str, np.ndarray],
    noiseless_imgs: np.ndarray,
    psfs: np.ndarray,
    noise_stamps: np.ndarray,
    sigma_passed: np.ndarray,
    jac_2x2: np.ndarray,
    *,
    apply_uberseg: bool = False,
    corr_fixnoise: np.ndarray | None = None,
    run_gs: bool = True,
    run_mcal: bool = True,
) -> dict[str, Any]:
    """Add noise to 4 shear arms, optionally run noise-replacement uberseg, and measure gs & mcal."""
    t0 = time.time()
    n_obj = len(pop["hlr"])
    noisy_4 = noiseless_imgs + noise_stamps[None, :, :, :].astype(np.float32)

    if apply_uberseg:
        # Apply DES Y3/Y6 noise-replacement uberseg per stamp (Pruned #10)
        rng_u = np.random.default_rng(20268888)
        for ai in range(4):
            for i in range(n_obj):
                noisy_4[ai, i] = _uberseg_noise_replace(
                    noisy_4[ai, i], float(sigma_passed[i]), rng_u
                ).astype(np.float32)

    out: dict[str, Any] = {}
    if run_gs:
        gs_arms = []
        for ai in range(4):
            gs_arms.append(
                _run_genshear(
                    noisy_4[ai], psfs, pop["dx"], pop["dy"], sigma_passed, pop["obj_seeds"], jac_2x2
                )
            )
        out["gs_0.4_smooth"] = _summarize_gs_4arms(gs_arms, pop["pair_id"])

    if run_mcal:
        mc_arms = []
        chunk = max(1, (n_obj + n_workers - 1) // n_workers)
        for ai in range(4):
            tasks = []
            for s0 in range(0, n_obj, chunk):
                s1 = min(n_obj, s0 + chunk)
                n_sub = corr_fixnoise[s0:s1] if corr_fixnoise is not None else None
                tasks.append((
                    s0, noisy_4[ai, s0:s1], psfs[s0:s1],
                    pop["dx"][s0:s1], pop["dy"][s0:s1],
                    pop["obj_seeds"][s0:s1], sigma_passed[s0:s1],
                    jac_2x2, n_sub,
                ))
            merged: dict[str, np.ndarray] = {}
            for s0, cols in pool.map(_metacal_worker, tasks):
                s1 = s0 + len(cols["flags"])
                for k, v in cols.items():
                    if k not in merged:
                        merged[k] = np.empty(n_obj, dtype=v.dtype)
                    merged[k][s0:s1] = v
            mc_arms.append(merged)
        out["mcal_0.707"] = _summarize_mcal_4arms(mc_arms, pop["pair_id"])

    dt = time.time() - t0
    msg_parts = [f"Arm `{arm_name}` ({dt:.1f}s):"]
    for est in ("gs_0.4_smooth", "mcal_0.707"):
        if est in out:
            r = out[est]
            msg_parts.append(
                f"{est}: m1={r['m1']*100:+.3f}±{r['m1_err']*100:.3f}%, "
                f"m2={r['m2']*100:+.3f}±{r['m2_err']*100:.3f}%, "
                f"c1={r['c1']*1e4:+.2f}e-4, sig_e={r['sigma_e']:.4f}, FoM={r['fom_per_pair']:.2f}"
            )
    log(" | ".join(msg_parts))
    return out


def _strip_jk(d: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-clean copy without raw jackknife arrays."""
    return {k: v for k, v in d.items() if not k.startswith("jk_")}


def main() -> None:
    t_start = time.time()
    n_workers = min(24, max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))))

    with open(STAGE1_JSON, "r") as f:
        s1_meta = json.load(f)
    s1_data = np.load(STAGE1_NPZ)
    p2d_mean = s1_data["p2d_mean"].astype(np.float64)
    p2d_iso = s1_data["p2d_iso"].astype(np.float64)
    p2d_worst = s1_data["p2d_worst"].astype(np.float64)
    real_stamps = s1_data["stamps"].astype(np.float64)
    real_pix_sig = s1_data["stamp_pix_sigma"].astype(np.float64)
    real_wgt_sig = s1_data["stamp_wgt_sigma"].astype(np.float64)

    r_eff_gs = float(s1_meta["aggregate"]["eff_var_ratio_mean_p2d"]["gs_moment_b_ratio"])
    r_eff_mcal = float(s1_meta["aggregate"]["eff_var_ratio_mean_p2d"]["mcal_reconv_ratio"])
    r_eff_common = 0.5 * (r_eff_gs + r_eff_mcal)
    log(
        f"Loaded Stage 1 empirical P_noise(kx, ky) from {s1_meta['n_tiles']} tiles "
        f"({len(real_stamps)} real empty sky stamps). "
        f"r_eff_gs={r_eff_gs:.4f}, r_eff_mcal={r_eff_mcal:.4f}, r_eff_common={r_eff_common:.4f}"
    )

    # Sample strictly Euclid DR1 S1-S4 population (2000 90-deg CRN pairs = 4000 galaxies)
    pop = sample_dr1_population(N_PAIRS, seed=20261216)
    n_obj = len(pop["hlr"])

    # Common Random Numbers (CRN) base unit white noise field
    rng = np.random.default_rng(20261217)
    unit_white = rng.standard_normal((n_obj, STAMP_SIZE, STAMP_SIZE))
    # Independent unit white noise for correlated Metacal fixnoise arm
    unit_fixnoise = rng.standard_normal((n_obj, STAMP_SIZE, STAMP_SIZE))

    # Build synthetic anisotropic stress-test spectrum (e_noise_1 = +0.10 on top of p2d_iso)
    m_p = p2d_iso.shape[0]
    k1 = np.fft.fftshift(np.fft.fftfreq(m_p)) * (2.0 * np.pi)
    kxx, kyy = np.meshgrid(k1, k1)
    cos2phi = np.where((kxx * kxx + kyy * kyy) > 0, (kxx * kxx - kyy * kyy) / np.maximum(kxx * kxx + kyy * kyy, 1e-30), 0.0)
    # P_stress(k) = P_iso(k) * (1 + alpha * cos(2 phi)); alpha=0.16 gives wedge e_noise_1 ≈ +0.10
    p2d_stress = p2d_iso * (1.0 + 0.16 * cos2phi)
    p2d_stress = np.maximum(p2d_stress, 1e-4)
    p2d_stress /= float(np.mean(p2d_stress))
    # Verify actual achieved e_noise_1_midk on a quick synthetic check
    stress_test_fields = synthesize_correlated_noise_batch(p2d_stress, 1.0, 128, STAMP_SIZE, np.random.default_rng(1))
    stress_meas = measure_2d_noise_power_and_acf(stress_test_fields, max_lag=2, apodize=False)
    log(f"Synthetic anisotropy stress spectrum verified: e_noise_1_midk={stress_meas.e_noise_1_midk:+.4f}, P_lowk={stress_meas.p_lowk_ratio:.3f}")

    # Render nominal diagonal WCS noiseless galaxies once (reused across 10 arms!)
    jac_nom = _make_wcs_jacobian(0.0, 0.0, PX_SCALE)
    jac_dist = _make_wcs_jacobian(0.015, 0.010, PX_SCALE)  # 1.5% MegaCam corner optical distortion

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        def _render_all(jac: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
            t_r = time.time()
            chunk = max(1, (n_obj + n_workers - 1) // n_workers)
            tasks = []
            for s0 in range(0, n_obj, chunk):
                s1 = min(n_obj, s0 + chunk)
                tasks.append((
                    s0, pop["hlr"][s0:s1], pop["sersic_n"][s0:s1],
                    pop["e1_int"][s0:s1], pop["e2_int"][s0:s1], pop["snr"][s0:s1],
                    pop["dx"][s0:s1], pop["dy"][s0:s1],
                    pop["psf_fwhm"][s0:s1], pop["psf_e1"][s0:s1], pop["psf_e2"][s0:s1],
                    jac,
                ))
            imgs_all = np.empty((4, n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
            psfs_all = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
            for s0, im_c, ps_c in pool.map(_render_chunk, tasks):
                s1 = s0 + len(ps_c)
                imgs_all[:, s0:s1] = im_c
                psfs_all[s0:s1] = ps_c
            log(f"Rendered {n_obj} galaxies x 4 arms ({label}) in {time.time() - t_r:.1f}s")
            return imgs_all, psfs_all

        imgs_nom, psfs_nom = _render_all(jac_nom, "nominal diagonal WCS")
        imgs_dist, psfs_dist = _render_all(jac_dist, "distorted WCS g=(+0.015,+0.010)")

        sig_ones = np.ones(n_obj, dtype=np.float64)
        sig_eff_gs = np.full(n_obj, np.sqrt(r_eff_gs), dtype=np.float64)
        sig_eff_mcal = np.full(n_obj, np.sqrt(r_eff_mcal), dtype=np.float64)

        # Generate CRN correlated noise realizations from the SAME unit_white
        noise_emp = synthesize_correlated_noise_batch(p2d_mean, 1.0, n_obj, STAMP_SIZE, rng, unit_white=unit_white)
        noise_iso = synthesize_correlated_noise_batch(p2d_iso, 1.0, n_obj, STAMP_SIZE, rng, unit_white=unit_white)
        noise_worst = synthesize_correlated_noise_batch(p2d_worst, 1.0, n_obj, STAMP_SIZE, rng, unit_white=unit_white)
        noise_stress = synthesize_correlated_noise_batch(p2d_stress, 1.0, n_obj, STAMP_SIZE, rng, unit_white=unit_white)
        noise_emp_fix = synthesize_correlated_noise_batch(p2d_mean, 1.0, n_obj, STAMP_SIZE, rng, unit_white=unit_fixnoise)

        # Prepare real empty UNIONS sky stamps (paired across 90-deg CRN partners with 90-deg
        # rotated OR distinct real sky stamps — use distinct random real sky stamps per object,
        # deterministic across pixvar vs wgtvar arms!)
        idx_real = rng.integers(0, len(real_stamps), size=n_obj)
        # Apply random 90-deg rotations? NO! Keep original MegaCam pixel orientation so any true
        # real-sky directional anisotropy (e_noise_1) is preserved intact!
        real_sel = real_stamps[idx_real]
        real_sig_p = np.maximum(real_pix_sig[idx_real], 1e-6)
        real_sig_w = np.maximum(real_wgt_sig[idx_real], 1e-6)
        real_sky_pixvar = real_sel / real_sig_p[:, None, None]
        real_sky_wgtvar = real_sel / real_sig_w[:, None, None]

        arms_raw: dict[str, dict[str, Any]] = {}

        # 1. Pure white Gaussian reference
        arms_raw["white_ref"] = _evaluate_arm(
            "white_ref", pool, n_workers, pop, imgs_nom, psfs_nom, unit_white, sig_ones, jac_nom
        )
        # 2. Empirical 24-tile mean Lanczos-3 correlated noise at identical single-pixel variance
        arms_raw["lanczos_emp_pixvar"] = _evaluate_arm(
            "lanczos_emp_pixvar", pool, n_workers, pop, imgs_nom, psfs_nom, noise_emp, sig_ones, jac_nom
        )
        # 3. Purely isotropic Lanczos-3 correlated noise at identical single-pixel variance
        arms_raw["lanczos_iso_pixvar"] = _evaluate_arm(
            "lanczos_iso_pixvar", pool, n_workers, pop, imgs_nom, psfs_nom, noise_iso, sig_ones, jac_nom
        )
        # 4. Empirical Lanczos-3 noise rescaled to matched large-aperture variance (sigma_eff = 1.0)
        arms_raw["lanczos_emp_apervar_scaled"] = _evaluate_arm(
            "lanczos_emp_apervar_scaled", pool, n_workers, pop, imgs_nom, psfs_nom,
            noise_emp / np.sqrt(r_eff_common), sig_ones, jac_nom
        )
        # 5. Empirical Lanczos-3 noise (sigma_pix=1) passing exact sigma_eff to each estimator
        arm_sigeff_gs = _evaluate_arm(
            "lanczos_emp_sigma_eff(gs)", pool, n_workers, pop, imgs_nom, psfs_nom,
            noise_emp, sig_eff_gs, jac_nom, run_gs=True, run_mcal=False
        )
        arm_sigeff_mc = _evaluate_arm(
            "lanczos_emp_sigma_eff(mcal)", pool, n_workers, pop, imgs_nom, psfs_nom,
            noise_emp, sig_eff_mcal, jac_nom, run_gs=False, run_mcal=True
        )
        arms_raw["lanczos_emp_sigma_eff"] = {**arm_sigeff_gs, **arm_sigeff_mc}

        # 6. Worst-case anisotropic real UNIONS tile
        arms_raw["lanczos_aniso_worst"] = _evaluate_arm(
            "lanczos_aniso_worst", pool, n_workers, pop, imgs_nom, psfs_nom, noise_worst, sig_ones, jac_nom
        )
        # 7. Synthetic e_noise_1 = +0.10 directional-anisotropy stress test
        arms_raw["lanczos_aniso_stress"] = _evaluate_arm(
            "lanczos_aniso_stress", pool, n_workers, pop, imgs_nom, psfs_nom, noise_stress, sig_ones, jac_nom
        )
        # 8. Empirical Lanczos-3 noise + 1.5% MegaCam corner WCS optical distortion Jacobian
        arms_raw["lanczos_wcs_distorted"] = _evaluate_arm(
            "lanczos_wcs_distorted", pool, n_workers, pop, imgs_dist, psfs_dist, noise_emp, sig_ones, jac_dist
        )
        # 8b. White noise + 1.5% WCS distortion (control to isolate WCS*correlated-noise cross-term!)
        arms_raw["white_wcs_distorted"] = _evaluate_arm(
            "white_wcs_distorted", pool, n_workers, pop, imgs_dist, psfs_dist, unit_white, sig_ones, jac_dist
        )
        # 9. Metacal correlated fixnoise (use_noise_image=True) vs default white fixnoise
        arms_raw["lanczos_mcal_corr_fixnoise"] = _evaluate_arm(
            "lanczos_mcal_corr_fixnoise", pool, n_workers, pop, imgs_nom, psfs_nom,
            noise_emp, sig_ones, jac_nom, corr_fixnoise=noise_emp_fix, run_gs=False, run_mcal=True
        )
        # 10. Real empty UNIONS sky stamps (exact single-pixel variance sigma_pix=1 + noise-replaced uberseg)
        arms_raw["real_empty_sky_pixvar"] = _evaluate_arm(
            "real_empty_sky_pixvar", pool, n_workers, pop, imgs_nom, psfs_nom,
            real_sky_pixvar, sig_ones, jac_nom, apply_uberseg=True
        )
        # 11. Real empty UNIONS sky stamps (normalized by SWarp weight-map sigma_wgt + noise-replaced uberseg)
        arms_raw["real_empty_sky_wgtvar"] = _evaluate_arm(
            "real_empty_sky_wgtvar", pool, n_workers, pop, imgs_nom, psfs_nom,
            real_sky_wgtvar, sig_ones, jac_nom, apply_uberseg=True
        )

    # Compute exact CRN paired differences relative to white_ref (and fixnoise diff vs lanczos_emp_pixvar)
    diffs_vs_white: dict[str, dict[str, Any]] = {}
    for arm_name, est_map in arms_raw.items():
        if arm_name == "white_ref":
            continue
        diffs_vs_white[arm_name] = {}
        for est in ("gs_0.4_smooth", "mcal_0.707"):
            if est in est_map and est in arms_raw["white_ref"]:
                diffs_vs_white[arm_name][est] = compute_paired_diff_and_fom(
                    est_map[est], arms_raw["white_ref"][est]
                )

    # Special paired diffs:
    # (a) Metacal correlated fixnoise minus white fixnoise (on identical lanczos_emp_pixvar stamps!)
    diff_mcal_corr_vs_white_fixnoise = compute_paired_diff_and_fom(
        arms_raw["lanczos_mcal_corr_fixnoise"]["mcal_0.707"],
        arms_raw["lanczos_emp_pixvar"]["mcal_0.707"],
    )
    # (b) WCS distorted correlated minus WCS distorted white (pure correlated-noise effect under WCS shear!)
    diff_wcs_lanczos_vs_white = {
        est: compute_paired_diff_and_fom(
            arms_raw["lanczos_wcs_distorted"][est],
            arms_raw["white_wcs_distorted"][est],
        )
        for est in ("gs_0.4_smooth", "mcal_0.707")
    }
    # (c) Real empty sky minus Gaussian Lanczos-3 (isolates non-Gaussian / faint unresolved sky tail!)
    diff_realsky_vs_lanczos = {
        est: compute_paired_diff_and_fom(
            arms_raw["real_empty_sky_pixvar"][est],
            arms_raw["lanczos_emp_pixvar"][est],
        )
        for est in ("gs_0.4_smooth", "mcal_0.707")
    }

    summary = {
        "n_pairs": N_PAIRS,
        "n_objects_per_arm": n_obj,
        "g_true": G_TRUE,
        "r_eff_gs": r_eff_gs,
        "r_eff_mcal": r_eff_mcal,
        "r_eff_common": r_eff_common,
        "stress_e_noise_1_midk": float(stress_meas.e_noise_1_midk),
        "elapsed_s": float(time.time() - t_start),
        "arms": {
            arm: {est: _strip_jk(val) for est, val in est_map.items()}
            for arm, est_map in arms_raw.items()
        },
        "diffs_vs_white": diffs_vs_white,
        "special_diffs": {
            "mcal_corr_fixnoise_vs_white_fixnoise": diff_mcal_corr_vs_white_fixnoise,
            "wcs_distorted_lanczos_vs_white": diff_wcs_lanczos_vs_white,
            "real_empty_sky_vs_gaussian_lanczos": diff_realsky_vs_lanczos,
        },
    }

    out_json = DELTA_DIR / "burst16_correlated_noise_shear_sims.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    log("=" * 76)
    log("KEY DIFFERENTIALS vs `white_ref` (CRN-paired):")
    for arm_name, est_map in diffs_vs_white.items():
        for est, d in est_map.items():
            log(
                f"  {arm_name:28s} | {est:13s} | "
                f"dm1={d['dm1']*100:+.3f}±{d['dm1_err']*100:.3f}%, "
                f"dm2={d['dm2']*100:+.3f}±{d['dm2_err']*100:.3f}%, "
                f"dm1-dm2={d['dm_aniso']*100:+.3f}±{d['dm_aniso_err']*100:.3f}%, "
                f"de1={d['de1']*1e4:+.2f}±{d['de1_err']*1e4:.2f}e-4, "
                f"d_sige={d['sigma_e_rel_diff']*100:+.2f}%, d_FoM={d['fom_rel_diff']*100:+.2f}%"
            )
    log(f"Saved -> {out_json} in {summary['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
