#!/usr/bin/env python3
"""Generate 20-tile real-sky Euclid DR1 Balrog catalog for UNIONS selection optimisation.

Produces strictly disjoint 10-tile training and 10-tile held-out oracle tables
for both decoupled `gs_0.4_smooth` (independent-band centroid, 0.02" astrometric
scatter) and `mcal_0.707` (5-branch ngmix GaussFit Metacal + magnification arms)
on 20 diverse real UNIONS CFIS MegaCam r-band tiles with noise-replaced uberseg
real sky backgrounds and strictly Euclid DR1 Wide North galaxy morphology.

HARD BLINDING WALL: Strictly synthetic/injected Balrog sources on real UNIONS sky
backgrounds. ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import os
from pathlib import Path
import time

from astropy.io import fits
import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import ngmix
import ngmix.metacal
import numpy as np
from scipy.ndimage import binary_dilation, label

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
OUT_PATH = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w15_unions_balrog_catalog.npz")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
ZP_CFIS = 30.0
G_STEP_EXT = 0.02
DKAPPA_EXT = 0.02
ASTROM_DECOUPLED_ARCSEC = 0.02  # Wave 11 production winner (Euclid VIS / independent band)

BINS = ("S1", "S2", "S3", "S4")
Z_MEANS = (0.2832, 0.4508, 0.6180, 0.9228)
Z_SIGMAS = (0.095, 0.115, 0.135, 0.210)
DZ_DMAG = (0.045, 0.060, 0.075, 0.110)
BIN_WEIGHTS = (0.746761126, 0.938432918, 1.015497772, 1.379770217)
SEED = 2026121815


def log(*args: object) -> None:
    print(f"[r1w15-balrog {time.strftime('%H:%M:%S')}]", *args, flush=True)


def select_diverse_unions_tiles(n_tiles: int = 20) -> list[dict[str, object]]:
    """Select `n_tiles` diverse real UNIONS CFIS MegaCam tiles spanning IQFINAL."""
    candidates: list[dict[str, object]] = []
    for p in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        parts = p.name.split(".")
        if len(parts) < 4:
            continue
        try:
            with fits.open(p, memmap=True) as hdul:
                hdr = hdul[0].header
                iq = float(hdr.get("IQFINAL", np.nan))
                ra = float(hdr["CRVAL1"])
                dec = float(hdr["CRVAL2"])
                gain = float(hdr.get("GAIN", 60.0))
                sat = float(hdr.get("SATURATE", 9000.0))
                cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
                cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
                px_scale = float(np.sqrt(cd11 * cd22) * 3600.0)
                n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (np.isfinite(iq) and 0.45 <= iq <= 1.05 and n1 >= 9000 and n2 >= 9000):
            continue
        candidates.append(
            {
                "tile_id": f"{parts[1]}.{parts[2]}",
                "path": str(p),
                "ra": ra,
                "dec": dec,
                "iqfinal": iq,
                "gain": gain,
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


def build_uberseg_noise_replaced(
    stamp: np.ndarray,
    sigma_sky: float,
    rng: np.random.Generator,
    detect_sigma: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Noise-replaced uberseg masking of neighboring real-sky sources (respects Pruned #10)."""
    h, w = stamp.shape
    cy, cx = h // 2, w // 2
    bad = ~np.isfinite(stamp) | (stamp == 0.0)
    det = (~bad) & (stamp > detect_sigma * sigma_sky)
    lbl, n_comp = label(det)
    keep = np.zeros_like(det, dtype=bool)
    if n_comp > 0:
        # Exclude any source overlapping the central 5x5 injection region from neighbor mask
        center_labels = set(np.unique(lbl[cy - 2 : cy + 3, cx - 2 : cx + 3])) - {0}
        neighbor = (lbl > 0) & (~np.isin(lbl, list(center_labels)))
        if np.any(neighbor):
            keep = binary_dilation(neighbor, iterations=1)
    mask_replace = bad | keep
    out = stamp.astype(np.float64).copy()
    if np.any(mask_replace):
        out[mask_replace] = rng.normal(0.0, sigma_sky, size=int(np.sum(mask_replace)))
    return out.astype(np.float32), np.zeros_like(mask_replace, dtype=bool)


def extract_real_sky_stamps(
    tile_info: dict[str, object],
    n_pairs: int,
    seed: int,
) -> np.ndarray:
    """Extract `n_pairs` noise-replaced uberseg real-sky stamps from a CFIS tile."""
    rng = np.random.default_rng(seed)
    n1, n2 = int(tile_info["naxis1"]), int(tile_info["naxis2"])
    med = float(tile_info["sky_med_adu"])
    sig = float(tile_info["sigma_sky_adu"])
    sat = float(tile_info["saturate"])
    half = STAMP_SIZE // 2
    margin = 400
    out = np.empty((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    with fits.open(tile_info["path"], memmap=True) as hdul:
        data = hdul[0].data
        got = 0
        tries = 0
        while got < n_pairs and tries < n_pairs * 20:
            tries += 1
            x0 = int(rng.integers(margin, n1 - margin))
            y0 = int(rng.integers(margin, n2 - margin))
            cut = np.asarray(data[y0 - half : y0 + half + 1, x0 - half : x0 + half + 1], dtype=np.float64)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            if np.mean((~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)) > 0.05:
                continue
            cut_sub = cut - med
            if np.mean(np.abs(cut_sub) > 15.0 * sig) > 0.15:
                continue
            cleaned, _ = build_uberseg_noise_replaced(cut_sub, sig, rng)
            out[got] = cleaned
            got += 1
        while got < n_pairs:
            out[got] = rng.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            got += 1
    return out


def _render_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render GalSim Sersic + Moffat PSF stamps for a chunk of galaxies across requested arms."""
    os.environ["OMP_NUM_THREADS"] = "1"
    (
        s0,
        flux,
        hlr,
        n_sersic,
        e1,
        e2,
        dx_sub,
        dy_sub,
        t_psf,
        e1_psf,
        e2_psf,
        sky_stamps,
        px_scale,
        arms,
    ) = args
    n_c = len(flux)
    psfs = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    imgs = {a: np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
    gsp = galsim.GSParams(maximum_fft_size=8192)

    for i in range(n_c):
        sc = float(px_scale[i])
        fwhm_psf = float(2.35482 * math.sqrt(0.5 * max(t_psf[i], 0.04)))
        # Match Moffat beta=3.5 FWHM so adaptive T_psf matches target
        psf = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_psf * 0.92, gsparams=gsp)
        e_p = math.hypot(e1_psf[i], e2_psf[i])
        if e_p > 1e-6:
            scale_ep = min(e_p, 0.25) / e_p
            psf = psf.shear(g1=float(e1_psf[i] * scale_ep), g2=float(e2_psf[i] * scale_ep))
        psf_img = psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto")
        p_arr = np.asarray(psf_img.array, dtype=np.float64)
        p_arr = p_arr / max(float(np.sum(p_arr)), 1e-12)
        psfs[i] = p_arr.astype(np.float32)

        gal0 = galsim.Sersic(
            n=float(n_sersic[i]),
            half_light_radius=float(hlr[i]),
            flux=float(flux[i]),
            gsparams=gsp,
        ).shear(g1=float(e1[i]), g2=float(e2[i]))
        offset = galsim.PositionD(float(dx_sub[i]), float(dy_sub[i]))

        for arm in arms:
            if arm == "ns":
                g_arm = gal0
            elif arm == "1p":
                g_arm = gal0.shear(g1=+G_STEP_EXT, g2=0.0)
            elif arm == "1m":
                g_arm = gal0.shear(g1=-G_STEP_EXT, g2=0.0)
            elif arm == "2p":
                g_arm = gal0.shear(g1=0.0, g2=+G_STEP_EXT)
            elif arm == "2m":
                g_arm = gal0.shear(g1=0.0, g2=-G_STEP_EXT)
            elif arm == "kp":
                mu = (1.0 - DKAPPA_EXT) ** (-2.0)
                g_arm = gal0.magnify(mu)
            elif arm == "km":
                mu = (1.0 + DKAPPA_EXT) ** (-2.0)
                g_arm = gal0.magnify(mu)
            else:
                raise ValueError(f"Unknown arm {arm!r}")
            conv = galsim.Convolve([g_arm, psf], gsparams=gsp)
            im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, offset=offset)
            imgs[arm][i] = (np.asarray(im.array, dtype=np.float32) + sky_stamps[i])
    return s0, {"psfs": psfs, "imgs": imgs}


def _metacal_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix GaussFit Metacal on noshear stamps + single-arm GaussFit on kp/km."""
    os.environ["OMP_NUM_THREADS"] = "1"
    (
        s0,
        imgs_ns,
        imgs_kp,
        imgs_km,
        psfs,
        dx_sub,
        dy_sub,
        sigma_sky,
        px_scale,
        obj_seeds,
        do_mag_arms,
    ) = args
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

    out: dict[str, np.ndarray] = {}
    for arm in ("ns", "1p", "1m", "2p", "2m"):
        out[f"det_{arm}"] = np.zeros(n_c, dtype=bool)
        out[f"mag_r_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"s2n_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"t_ratio_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"e1_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
        out[f"e2_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
    out["r_gamma_ns"] = np.full(n_c, np.nan, dtype=np.float64)

    if do_mag_arms:
        for arm in ("kp", "km"):
            out[f"det_{arm}"] = np.zeros(n_c, dtype=bool)
            out[f"mag_r_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
            out[f"s2n_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)
            out[f"t_ratio_{arm}"] = np.full(n_c, np.nan, dtype=np.float64)

    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
        sig = float(sigma_sky[i])
        sc = float(px_scale[i])
        im = imgs_ns[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        wgt = np.full_like(im, 1.0 / (sig * sig))
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        psf_obs = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
        obs = ngmix.Observation(image=im, weight=wgt, jacobian=jac, psf=psf_obs)

        try:
            res, obs_dict = boot.go(obs)
            tpsf_ns = float(obs_dict["noshear"].psf.meta["result"]["T"])
            arm_map = [("ns", "noshear"), ("1p", "1p"), ("1m", "1m"), ("2p", "2p"), ("2m", "2m")]
            for short, long_k in arm_map:
                rk = res[long_k]
                tpsf_k = float(obs_dict[long_k].psf.meta["result"]["T"])
                if rk["flags"] == 0 and tpsf_k > 0 and rk["flux"] > 1e-3 and rk["s2n"] > 1.0 and rk["T"] > 0.0:
                    out[f"det_{short}"][i] = True
                    out[f"mag_r_{short}"][i] = ZP_CFIS - 2.5 * math.log10(float(rk["flux"]))
                    out[f"s2n_{short}"][i] = float(rk["s2n"])
                    out[f"t_ratio_{short}"][i] = float(rk["T"] / tpsf_k)
                    out[f"e1_{short}"][i] = float(rk["g"][0])
                    out[f"e2_{short}"][i] = float(rk["g"][1])
            if out["det_1p"][i] and out["det_1m"][i] and out["det_2p"][i] and out["det_2m"][i]:
                r11 = (out["e1_1p"][i] - out["e1_1m"][i]) / 0.02
                r22 = (out["e2_2p"][i] - out["e2_2m"][i]) / 0.02
                out["r_gamma_ns"][i] = 0.5 * (r11 + r22)

            if do_mag_arms and tpsf_ns > 0:
                for arm, arr_m in (("kp", imgs_kp), ("km", imgs_km)):
                    rng.seed((int(obj_seeds[i]) + 999) & 0xFFFFFFFF)
                    im_m = arr_m[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
                    obs_m = ngmix.Observation(image=im_m, weight=wgt, jacobian=jac, psf=psf_obs)
                    psf_runner.go(obs_m.psf)
                    r_m = runner.go(obs_m)
                    if r_m["flags"] == 0 and r_m["flux"] > 1e-3 and r_m["s2n"] > 1.0 and r_m["T"] > 0.0:
                        out[f"det_{arm}"][i] = True
                        out[f"mag_r_{arm}"][i] = ZP_CFIS - 2.5 * math.log10(float(r_m["flux"]))
                        out[f"s2n_{arm}"][i] = float(r_m["s2n"])
                        out[f"t_ratio_{arm}"][i] = float(r_m["T"] / tpsf_ns)
        except Exception:
            continue
    return s0, out


def measure_genshear_arm(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx_cen: np.ndarray,
    dy_cen: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run decoupled Fourier-space `genshear` moments with wide selection to extract raw observables."""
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
    # Wide internal selection so raw e, R_naive, lnsnr, ln_rho are preserved for downstream
    # differentiable selection.selected_sample optimisation & oracle closure.
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(2.0, 5000.0), size=(0.10, 15.0), delta=0.05),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    extra = est.extra
    lnsnr = np.asarray(extra["lnsnr"], dtype=np.float64)
    ln_rho = np.asarray(extra["ln_rho"], dtype=np.float64)
    t_psf = np.asarray(extra["T_psf"], dtype=np.float64)
    r_naive = np.asarray(extra["R_naive"], dtype=np.float64)
    e = np.asarray(est.e, dtype=np.float64)
    flags = np.asarray(est.flags, dtype=np.int32)

    s2n = np.exp(np.clip(lnsnr, -5.0, 10.0))
    # Exact inversion of genshear's moments_size_thresholds mapping:
    # sig2_gamma = 0.5 * (gamma_scale^2) * T_psf, sig2_w = sig2_gamma + moments_size2 (0.09),
    # rho = 2 * s2 * sig2_w / (s2 + sig2_w), s2 = 0.5 * T_gal + sig2_gamma -> T_ratio = T_gal / T_psf.
    sig2_g = 0.5 * (1.25**2) * np.maximum(t_psf, 0.04)
    sig2_w = sig2_g + 0.09
    rho = np.exp(np.clip(ln_rho, -8.0, 2.0))
    denom = np.maximum(2.0 * sig2_w - rho, 1e-6)
    s2_tot = rho * sig2_w / denom
    t_ratio = np.clip(2.0 * (s2_tot - sig2_g) / np.maximum(t_psf, 0.04), 0.05, 15.0)

    # Also compute Gaussian-aperture flux in ADU for measured r-band magnitude
    yy, xx = np.mgrid[:STAMP_SIZE, :STAMP_SIZE]
    r2_px = (xx[None, :, :] - (half + dx_cen)[:, None, None]) ** 2 + (
        yy[None, :, :] - (half + dy_cen)[:, None, None]
    ) ** 2
    r_ap_px = np.clip(np.sqrt(np.maximum(t_psf, 0.05) + 0.35) / px_scale, 2.5, 9.0)
    w_ap = np.exp(-0.5 * r2_px / (r_ap_px[:, None, None] ** 2))
    flux_raw = np.sum(imgs.astype(np.float64) * w_ap, axis=(1, 2))
    flux_est = 2.0 * flux_raw

    r_gamma = 0.5 * (r_naive[:, 0, 0] + r_naive[:, 1, 1])

    det = (
        (flags == 0)
        & np.isfinite(s2n)
        & np.isfinite(t_ratio)
        & np.isfinite(e[:, 0])
        & np.isfinite(e[:, 1])
        & np.isfinite(r_gamma)
        & (s2n > 3.0)
        & (flux_est > 1.0)
    )
    mag_r = np.where(det, ZP_CFIS - 2.5 * np.log10(np.maximum(flux_est, 1.0)), np.nan)
    return {
        "det": det,
        "mag_r": mag_r,
        "s2n": np.where(det, s2n, np.nan),
        "t_ratio": np.where(det, t_ratio, np.nan),
        "e1": np.where(det, e[:, 0], np.nan),
        "e2": np.where(det, e[:, 1], np.nan),
        "r_gamma": np.where(det, r_gamma, np.nan),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tiles", type=int, default=20)
    ap.add_argument("--pairs-per-bin-tile", type=int, default=80)
    ap.add_argument("--n-workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tiles = select_diverse_unions_tiles(args.n_tiles)
    log(f"Selected {len(tiles)} diverse real UNIONS tiles (IQ {tiles[0]['iqfinal']:.3f}-{tiles[-1]['iqfinal']:.3f}\")")

    burst9 = np.load(BURST9_NPZ)
    n_pairs_tot = len(tiles) * len(BINS) * args.pairs_per_bin_tile
    n_obj_tot = 2 * n_pairs_tot
    log(f"Total population: {n_pairs_tot:,} 90-deg CRN pairs = {n_obj_tot:,} galaxies (50% train tiles / 50% disjoint oracle tiles)")

    # Allocate truth arrays
    tile_idx = np.empty(n_obj_tot, dtype=np.int32)
    is_oracle = np.empty(n_obj_tot, dtype=bool)
    bin_id = np.empty(n_obj_tot, dtype=np.int8)
    pop_weight = np.empty(n_obj_tot, dtype=np.float64)
    z_true = np.empty(n_obj_tot, dtype=np.float64)
    mag_r_true = np.empty(n_obj_tot, dtype=np.float64)
    flux_true = np.empty(n_obj_tot, dtype=np.float64)
    hlr_true = np.empty(n_obj_tot, dtype=np.float64)
    n_sersic = np.empty(n_obj_tot, dtype=np.float64)
    e1_true = np.empty(n_obj_tot, dtype=np.float64)
    e2_true = np.empty(n_obj_tot, dtype=np.float64)
    e_abs_true = np.empty(n_obj_tot, dtype=np.float64)
    dx_sub = np.empty(n_obj_tot, dtype=np.float64)
    dy_sub = np.empty(n_obj_tot, dtype=np.float64)
    dx_dec = np.empty(n_obj_tot, dtype=np.float64)
    dy_dec = np.empty(n_obj_tot, dtype=np.float64)
    t_psf = np.empty(n_obj_tot, dtype=np.float64)
    psf_fwhm = np.empty(n_obj_tot, dtype=np.float64)
    e1_psf = np.empty(n_obj_tot, dtype=np.float64)
    e2_psf = np.empty(n_obj_tot, dtype=np.float64)
    sigma_sky = np.empty(n_obj_tot, dtype=np.float64)
    depth_5sig = np.empty(n_obj_tot, dtype=np.float64)
    px_scale = np.empty(n_obj_tot, dtype=np.float64)
    obj_seeds = np.empty(n_obj_tot, dtype=np.int64)
    sky_stamps = np.empty((n_obj_tot, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    cursor = 0
    for ti, tinfo in enumerate(tiles):
        sig_t = float(tinfo["sigma_sky_adu"])
        sc_t = float(tinfo["pixel_scale"])
        iq_t = float(tinfo["iqfinal"])
        t_tile = 2.0 * (iq_t / 2.35482) ** 2
        # 5-sigma point-source limiting magnitude
        sig_psf_px = (iq_t / 2.35482) / sc_t
        flux_5sig = 5.0 * sig_t * math.sqrt(4.0 * math.pi * sig_psf_px**2)
        dep_t = ZP_CFIS - 2.5 * math.log10(max(flux_5sig, 1e-3))
        oracle_flag = (ti % 2) == 1

        for bi, bname in enumerate(BINS):
            n_pb = args.pairs_per_bin_tile
            tb_key = ti * 10 + bi
            rng = np.random.default_rng(SEED + tb_key * 100003)

            st_sky = extract_real_sky_stamps(tinfo, n_pb, seed=SEED + 900000 + tb_key * 1013)

            hlr_p = np.asarray(burst9[f"dr1_{bname}_hlr"], dtype=np.float64)
            n_p = np.asarray(burst9[f"dr1_{bname}_n"], dtype=np.float64)
            e_p = np.asarray(burst9[f"dr1_{bname}_e"], dtype=np.float64)
            snr_p = np.asarray(burst9[f"dr1_{bname}_snr"], dtype=np.float64)
            ok = (
                np.isfinite(hlr_p) & (hlr_p >= 0.08) & (hlr_p <= 1.80)
                & np.isfinite(n_p) & np.isfinite(e_p)
                & np.isfinite(snr_p) & (snr_p >= 5.0) & (snr_p <= 350.0)
            )
            valid = np.flatnonzero(ok)
            idx = valid[rng.integers(0, len(valid), size=n_pb)]
            hlr_d = np.clip(hlr_p[idx], 0.10, 1.50)
            n_d = np.clip(n_p[idx], 0.50, 4.00)
            e_d = np.clip(e_p[idx], 0.0, 0.70)
            # Extend faint tail slightly (20% of S3/S4 down by 0.45 mag) so P_det & S/N=10 boundary are well-sampled
            snr_d = snr_p[idx].copy()
            if bi >= 2:
                faint_tail = rng.random(n_pb) < 0.25
                snr_d[faint_tail] *= rng.uniform(0.45, 0.85, size=int(np.sum(faint_tail)))

            phi = rng.uniform(0.0, np.pi, size=n_pb)
            e1_0 = e_d * np.cos(2.0 * phi)
            e2_0 = e_d * np.sin(2.0 * phi)
            dx_0 = rng.uniform(-0.5, 0.5, size=n_pb)
            dy_0 = rng.uniform(-0.5, 0.5, size=n_pb)

            sig_gal = hlr_d / 1.18
            sig_psf = iq_t / 2.35482
            n_eff_pix = 4.0 * np.pi * (sig_gal**2 + sig_psf**2) / (sc_t**2)
            fl_d = snr_d * sig_t * np.sqrt(n_eff_pix)
            mr_d = ZP_CFIS - 2.5 * np.log10(np.maximum(fl_d, 1.0))

            # Realistic correlated true z within each S1-S4 bin
            mr_med = float(np.median(mr_d))
            z_d = np.clip(
                Z_MEANS[bi] + DZ_DMAG[bi] * (mr_d - mr_med) + rng.normal(0.0, Z_SIGMAS[bi], size=n_pb),
                0.04,
                2.35,
            )

            # Realistic MegaCam coadd PSF moments per pair
            tp_d = np.clip(t_tile * rng.normal(1.0, 0.04, size=n_pb), 0.06, 0.45)
            ep1_d = rng.normal(0.0, 0.025, size=n_pb)
            ep2_d = rng.normal(0.0, 0.025, size=n_pb)

            # Decoupled independent-band centroid jitter (0.02" = ~0.108 px, Wave 11 production winner)
            ast_px = ASTROM_DECOUPLED_ARCSEC / sc_t
            ddx_a = rng.normal(0.0, ast_px, size=n_pb)
            ddy_a = rng.normal(0.0, ast_px, size=n_pb)
            ddx_b = rng.normal(0.0, ast_px, size=n_pb)
            ddy_b = rng.normal(0.0, ast_px, size=n_pb)

            # Fill 90-deg CRN pair (member A: e, member B: -e)
            sl = slice(cursor, cursor + 2 * n_pb)
            tile_idx[sl] = ti
            is_oracle[sl] = oracle_flag
            bin_id[sl] = bi
            pop_weight[sl] = BIN_WEIGHTS[bi]
            z_true[sl] = np.repeat(z_d, 2)
            mag_r_true[sl] = np.repeat(mr_d, 2)
            flux_true[sl] = np.repeat(fl_d, 2)
            hlr_true[sl] = np.repeat(hlr_d, 2)
            n_sersic[sl] = np.repeat(n_d, 2)
            e_abs_true[sl] = np.repeat(e_d, 2)
            e1_pair = np.empty(2 * n_pb, dtype=np.float64)
            e2_pair = np.empty(2 * n_pb, dtype=np.float64)
            e1_pair[0::2], e1_pair[1::2] = e1_0, -e1_0
            e2_pair[0::2], e2_pair[1::2] = e2_0, -e2_0
            e1_true[sl] = e1_pair
            e2_true[sl] = e2_pair
            dx_sub[sl] = np.repeat(dx_0, 2)
            dy_sub[sl] = np.repeat(dy_0, 2)
            dxc = np.empty(2 * n_pb, dtype=np.float64)
            dyc = np.empty(2 * n_pb, dtype=np.float64)
            dxc[0::2], dxc[1::2] = dx_0 + ddx_a, dx_0 + ddx_b
            dyc[0::2], dyc[1::2] = dy_0 + ddy_a, dy_0 + ddy_b
            dx_dec[sl] = dxc
            dy_dec[sl] = dyc
            t_psf[sl] = np.repeat(tp_d, 2)
            psf_fwhm[sl] = np.repeat(2.35482 * np.sqrt(0.5 * tp_d), 2)
            e1_psf[sl] = np.repeat(ep1_d, 2)
            e2_psf[sl] = np.repeat(ep2_d, 2)
            sigma_sky[sl] = sig_t
            depth_5sig[sl] = dep_t
            px_scale[sl] = sc_t
            obj_seeds[sl] = SEED + 10_000_000 + np.arange(cursor, cursor + 2 * n_pb, dtype=np.int64)
            sky_stamps[sl] = np.repeat(st_sky, 2, axis=0)
            cursor += 2 * n_pb

    log(f"Built truth & real-sky stamps in {time.perf_counter() - t0:.1f}s")

    # Separate train and oracle indices
    idx_tr = np.flatnonzero(~is_oracle)
    idx_or = np.flatnonzero(is_oracle)

    def _run_split(idx_sub: np.ndarray, arms: tuple[str, ...], do_mag_mcal: bool, label_str: str) -> dict[str, np.ndarray]:
        t_s = time.perf_counter()
        n_s = len(idx_sub)
        chunk = max(128, (n_s + args.n_workers - 1) // args.n_workers)
        tasks = []
        for s0 in range(0, n_s, chunk):
            s1 = min(s0 + chunk, n_s)
            ii = idx_sub[s0:s1]
            tasks.append(
                (
                    s0,
                    flux_true[ii],
                    hlr_true[ii],
                    n_sersic[ii],
                    e1_true[ii],
                    e2_true[ii],
                    dx_sub[ii],
                    dy_sub[ii],
                    t_psf[ii],
                    e1_psf[ii],
                    e2_psf[ii],
                    sky_stamps[ii],
                    px_scale[ii],
                    arms,
                )
            )
        psfs_s = np.empty((n_s, PSF_SIZE, PSF_SIZE), dtype=np.float32)
        imgs_s = {a: np.empty((n_s, STAMP_SIZE, STAMP_SIZE), dtype=np.float32) for a in arms}
        with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
            for s0, res in ex.map(_render_chunk, tasks):
                m = len(res["psfs"])
                psfs_s[s0 : s0 + m] = res["psfs"]
                for a in arms:
                    imgs_s[a][s0 : s0 + m] = res["imgs"][a]
        log(f"[{label_str}] Rendered {n_s:,} x {len(arms)} stamps in {time.perf_counter() - t_s:.1f}s")

        # 1. Measure decoupled genshear on all arms
        t_g = time.perf_counter()
        out: dict[str, np.ndarray] = {}
        for a in arms:
            gs_a = measure_genshear_arm(
                imgs_s[a],
                psfs_s,
                dx_dec[idx_sub],
                dy_dec[idx_sub],
                sigma_sky[idx_sub],
                px_scale[idx_sub],
                obj_seeds[idx_sub],
            )
            for k, v in gs_a.items():
                out[f"gs_{k}_{a}"] = v
        log(f"[{label_str}] Measured decoupled genshear ({len(arms)} arms) in {time.perf_counter() - t_g:.1f}s")

        # 2. Measure ngmix Metacal in parallel
        t_m = time.perf_counter()
        m_tasks = []
        for s0 in range(0, n_s, chunk):
            s1 = min(s0 + chunk, n_s)
            ii = idx_sub[s0:s1]
            m_tasks.append(
                (
                    s0,
                    imgs_s["ns"][s0:s1],
                    imgs_s["kp"][s0:s1] if do_mag_mcal else imgs_s["ns"][s0:s1][:1],
                    imgs_s["km"][s0:s1] if do_mag_mcal else imgs_s["ns"][s0:s1][:1],
                    psfs_s[s0:s1],
                    dx_sub[ii],
                    dy_sub[ii],
                    sigma_sky[ii],
                    px_scale[ii],
                    obj_seeds[ii],
                    do_mag_mcal,
                )
            )
        mcal_cols: dict[str, np.ndarray] = {}
        with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
            for s0, res in ex.map(_metacal_chunk, m_tasks):
                m = len(res["det_ns"])
                if not mcal_cols:
                    for k, v in res.items():
                        mcal_cols[k] = np.empty(n_s, dtype=v.dtype)
                for k, v in res.items():
                    mcal_cols[k][s0 : s0 + m] = v
        for k, v in mcal_cols.items():
            out[f"mc_{k}"] = v
        log(f"[{label_str}] Measured ngmix Metacal in {time.perf_counter() - t_m:.1f}s")

        # Attach truth columns
        for name, arr in (
            ("tile_id", tile_idx[idx_sub]),
            ("bin_id", bin_id[idx_sub]),
            ("pop_weight", pop_weight[idx_sub]),
            ("z", z_true[idx_sub]),
            ("mag_r_true", mag_r_true[idx_sub]),
            ("hlr_true", hlr_true[idx_sub]),
            ("n_sersic", n_sersic[idx_sub]),
            ("e1_true", e1_true[idx_sub]),
            ("e2_true", e2_true[idx_sub]),
            ("e_abs_true", e_abs_true[idx_sub]),
            ("psf_fwhm", psf_fwhm[idx_sub]),
            ("e1_psf", e1_psf[idx_sub]),
            ("e2_psf", e2_psf[idx_sub]),
            ("depth", depth_5sig[idx_sub]),
        ):
            out[name] = arr
        return out

    # Train split: ns, 1p, 1m (for genshear paired response); Metacal gives 5 arms from ns
    tr_out = _run_split(idx_tr, ("ns", "1p", "1m"), False, "train-10tiles")
    # Held-out oracle split: all 7 arms (ns, 1p, 1m, 2p, 2m, kp, km)
    or_out = _run_split(idx_or, ("ns", "1p", "1m", "2p", "2m", "kp", "km"), True, "oracle-10tiles")

    save_dict: dict[str, np.ndarray] = {}
    for k, v in tr_out.items():
        save_dict[f"tr_{k}"] = v
    for k, v in or_out.items():
        save_dict[f"or_{k}"] = v
    save_dict["tile_iq"] = np.array([float(t["iqfinal"]) for t in tiles], dtype=np.float64)
    save_dict["tile_ids"] = np.array([str(t["tile_id"]) for t in tiles])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **save_dict)
    log(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s total.")


if __name__ == "__main__":
    main()
