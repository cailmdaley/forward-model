#!/usr/bin/env python3
"""Curiosity Delta Burst 26 (Stage 1): High-Precision 90-deg CRN Sky-Pedestal,
Gradient & Curvature Balrog Shear-Response Closure (`gs_0.4_smooth` vs `mcal_0.707`).

Measures:
1. Uniform sky-pedestal sensitivity `dm / d(delta_b_img / sigma)`, curvature `d^2 m / db^2`,
   and selection/shear response decomposition (`R_gamma`, `R_sel`, `n_eff`) across
   `delta_b_img in {-0.05, -0.02, 0.0, +0.02, +0.05} sigma_sky` on 20 diverse real UNIONS
   CFIS MegaCam r-band coadd tiles (`8,000` 90-deg CRN pairs = `16,000` galaxies across
   `S1-S4`, noise-replaced uberseg real sky, strictly Euclid DR1 Wide North MER/VIS
   morphology). Compares:
   - `gs_0.4_smooth` (decoupled 0.02" centroid, smooth Stein weights)
   - `gs_0.4_unw` (decoupled 0.02" centroid, near-binary weights)
   - `mcal_0.707` (unweighted ngmix 5-branch Metacal, S/N > 10, T/T_PSF > 0.707)
   - `mcal_0.707_smooth` (smooth-weighted ngmix 5-branch Metacal)
   - `mcal_0.5` (ShapePipe v2.1 cut: S/N > 10, T/T_PSF > 0.50)
2. Local radial sky-gradient (`g_x = db/dr`) and quadrupole/isotropic curvature
   (`c_Q = 0.25 [b'' - b'/R]`, `c_iso = 0.25 [b'' + b'/R]`) additive tangential shear
   `Delta gamma_t` and multiplicative bias `Delta m` sensitivity on paired `±` arms.

SIGN CONVENTION:
- `delta_b_img > 0` = positive sky pedestal LEFT IN the background-subtracted image.
- SExtractor over-subtraction by `+delta_b_model > 0` leaves `delta_b_img = -delta_b_model < 0`.

HARD BLINDING WALL:
- Strictly synthetic/injected Balrog galaxies with Euclid DR1 Wide North morphology
  on real UNIONS sky backgrounds (zero Q1, zero real UNIONS galaxy shear).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

from astropy.io import fits
import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import ngmix
import ngmix.metacal
import numpy as np

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "sky_background_forensics.py"
_spec = importlib.util.spec_from_file_location("sky_background_forensics", _mod_path)
assert _spec is not None and _spec.loader is not None
_sbf = importlib.util.module_from_spec(_spec)
sys.modules["sky_background_forensics"] = _sbf
_spec.loader.exec_module(_sbf)

SIGN_CONVENTION_NOTE = _sbf.SIGN_CONVENTION_NOTE
build_uberseg_noise_replaced_stamp = _sbf.build_uberseg_noise_replaced_stamp
compute_lower_tail_sky_sigma = _sbf.compute_lower_tail_sky_sigma
make_sky_perturbation_stamp = _sbf.make_sky_perturbation_stamp
summarize_gradient_curvature_response = _sbf.summarize_gradient_curvature_response
summarize_paired_pedestal_slope = _sbf.summarize_paired_pedestal_slope

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst26_stage1_balrog_sky_response.json")

SOURCE_BINS = ("S1", "S2", "S3", "S4")
PEDESTAL_LEVELS = (-0.05, -0.02, 0.0, 0.02, 0.05)

N_TILES = 20
N_PAIRS_PER_TILE_BIN = 60  # 20 * 4 * 60 = 4,800 90-deg CRN pairs (9,600 galaxies)
N_GRAD_PAIRS_PER_TILE_BIN = 30  # 20 * 4 * 30 = 2,400 pairs (4,800 galaxies) for grad/curv arms

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
G_STEP_EXT = 0.02
ASTROM_DECOUPLED_ARCSEC = 0.02  # Wave 11/12 production decoupled centroid

# Gradient & curvature test amplitudes (in sigma_sky / arcsec and sigma_sky / arcsec^2)
GRAD_AMP = 0.05   # +/- 0.05 sigma/arcsec -> +/- 0.25 sigma across 10" stamp
QUAD_AMP = 0.008  # +/- 0.008 sigma/arcsec^2 -> +/- 0.072 sigma at 3"
ISO_AMP = 0.008   # +/- 0.008 sigma/arcsec^2

SEED = 2026121826
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))


def log(msg: str, t0: float) -> None:
    print(f"[burst26-s1 {time.time() - t0:6.1f}s] {msg}", flush=True)


def select_20_diverse_cfis_tiles(t0: float) -> list[dict[str, object]]:
    """Select 20 diverse real UNIONS CFIS r-band coadd tiles across IQFINAL & Dec."""
    cands: list[dict[str, object]] = []
    for p in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        try:
            with fits.open(p, memmap=True) as hdul:
                hdr = hdul[0].header
                iq = float(hdr.get("IQFINAL", np.nan))
                ra0 = float(hdr["CRVAL1"])
                dec0 = float(hdr["CRVAL2"])
                sat = float(hdr.get("SATURATE", 9000.0))
                cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
                cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
                px_scale = 0.5 * (cd11 + cd22) * 3600.0
                if not (np.isfinite(iq) and 0.45 <= iq <= 0.95):
                    continue
                cands.append(
                    {
                        "path": str(p),
                        "name": p.name,
                        "iqfinal": iq,
                        "ra": ra0,
                        "dec": dec0,
                        "sat": sat,
                        "px_scale": px_scale,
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


def extract_tile_sky_stamps(
    tile_info: dict[str, object], n_stamps: int, seed: int
) -> tuple[np.ndarray, float]:
    """Extract `n_stamps` noise-replaced uberseg real-sky cutouts from one CFIS tile."""
    rng = np.random.default_rng(seed)
    half = STAMP_SIZE // 2
    sat = float(tile_info["sat"])
    with fits.open(tile_info["path"], memmap=True) as hdul:
        data = hdul[0].data
        n2, n1 = data.shape
        # Estimate robust lower-tail sky sigma from interior sub-sample
        sub = np.asarray(data[1000:n2 - 1000:5, 1000:n1 - 1000:5], dtype=np.float64)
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
            cleaned, _ = build_uberseg_noise_replaced_stamp(cut_sub, sig, rng)
            stamps[got] = cleaned
            got += 1
        while got < n_stamps:
            stamps[got] = rng.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            got += 1
    return stamps, float(sig)


def _render_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render GalSim Sersic + Moffat PSF stamps for 3 external shear arms: ns, +g1, -g1."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, flux, hlr, n_sersic, e1, e2, dx_sub, dy_sub, t_psf, e1_psf, e2_psf, sky_stamps, px_scale = args
    n_c = len(flux)
    psfs = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    imgs_ns = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gp = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gm = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    gsp = galsim.GSParams(maximum_fft_size=8192)

    for i in range(n_c):
        sc = float(px_scale[i])
        fwhm_psf = float(2.35482 * math.sqrt(0.5 * max(float(t_psf[i]), 0.04)))
        psf = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_psf * 0.92, gsparams=gsp)
        e_p = math.hypot(float(e1_psf[i]), float(e2_psf[i]))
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

        for g_arm, target in (
            (gal0, imgs_ns),
            (gal0.shear(g1=G_STEP_EXT, g2=0.0), imgs_gp),
            (gal0.shear(g1=-G_STEP_EXT, g2=0.0), imgs_gm),
        ):
            conv = galsim.Convolve([g_arm, psf], gsparams=gsp)
            im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, offset=offset)
            target[i] = np.asarray(im.array, dtype=np.float32) + sky_stamps[i]
    return s0, {"psfs": psfs, "ns": imgs_ns, "gp": imgs_gp, "gm": imgs_gm}


def run_genshear_arm(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx_cen: np.ndarray,
    dy_cen: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
    *,
    snr_range: tuple[float, float],
    size_range: tuple[float, float],
    delta: float,
) -> dict[str, np.ndarray]:
    """Run decoupled genshear Moments on a batch of stamps."""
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
        selection=GsSelection(snr=snr_range, size=size_range, delta=delta),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    e = np.asarray(est.e, dtype=np.float64)
    R = np.asarray(est.R, dtype=np.float64)
    w = np.asarray(est.w, dtype=np.float64)
    flags = np.asarray(est.flags, dtype=np.int32)
    r11 = R[:, 0, 0]
    r_iso = 0.5 * (R[:, 0, 0] + R[:, 1, 1])
    det = (flags == 0) & np.isfinite(e[:, 0]) & np.isfinite(e[:, 1]) & np.isfinite(r_iso) & (w > 0.0)
    return {
        "det": det,
        "w": np.where(det, w, 0.0),
        "e1": np.where(det, e[:, 0], np.nan),
        "e2": np.where(det, e[:, 1], np.nan),
        "R11": np.where(det, r11, np.nan),
        "R": np.where(det, r_iso, np.nan),
    }


def _metacal_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix Metacal on ns arm + single-arm GaussFit on +g1/-g1 arms.

    Stores raw `(flags, s2n, T, T_psf, e1, e2)` for all 5 Metacal branches + gp/gm
    so `mcal_0.707`, `mcal_0.707_smooth`, and `mcal_0.5` can all be evaluated with
    exact selection-inclusive `R_gamma` and `R_sel` from the same fits.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs_ns, imgs_gp, imgs_gm, psfs, dx_sub, dy_sub, sigma_sky, px_scale, obj_seeds = args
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
    for arm in ("noshear", "1p", "1m", "2p", "2m", "gp", "gm"):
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
        jac = ngmix.DiagonalJacobian(
            row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc
        )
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

        # Fast single-arm GaussFit on external +g1 and -g1 sheared stamps
        psf_fit_res = psf_runner.go(psf_obs)
        if psf_fit_res.get("flags", 1) != 0:
            continue
        t_psf_ext = float(psf_fit_res.get("T", np.nan))
        if not (np.isfinite(t_psf_ext) and t_psf_ext > 1e-4):
            continue
        psf_obs_ext = ngmix.Observation(
            image=p_arr,
            weight=np.ones_like(p_arr) * 1e6,
            jacobian=p_jac,
            gmix=psf_fit_res.get_gmix(),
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
    imgs_gp: np.ndarray,
    imgs_gm: np.ndarray,
    psfs: np.ndarray,
    dx_sub: np.ndarray,
    dy_sub: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    obj_seeds: np.ndarray,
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
                imgs_gp[s0:s1],
                imgs_gm[s0:s1],
                psfs[s0:s1],
                dx_sub[s0:s1],
                dy_sub[s0:s1],
                sigma_sky[s0:s1],
                px_scale[s0:s1],
                obj_seeds[s0:s1],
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


def _smooth_sigmoid_weight(
    s2n: np.ndarray, trat: np.ndarray, ok: np.ndarray, *, snr_min: float, t_min: float, smooth: bool
) -> np.ndarray:
    """Compute binary or smooth-ramp selection weight for Metacal."""
    base = ok & np.isfinite(s2n) & np.isfinite(trat) & (s2n < 500.0) & (trat < 9.0)
    if not smooth:
        return np.where(base & (s2n > snr_min) & (trat > t_min), 1.0, 0.0)
    # Smooth C1 logistic ramp (width ~25% of threshold, matching gs_0.4_smooth delta=0.25)
    ws = 1.0 / (1.0 + np.exp(-np.clip((s2n - snr_min) / (0.25 * snr_min), -30.0, 30.0)))
    wt = 1.0 / (1.0 + np.exp(-np.clip((trat - t_min) / (0.25 * t_min), -30.0, 30.0)))
    return np.where(base & (s2n > 0.5 * snr_min) & (trat > 0.5 * t_min), ws * wt, 0.0)


def eval_metacal_jk(
    mc: dict[str, np.ndarray],
    tile_ids: np.ndarray,
    sel_mask: np.ndarray,
    *,
    snr_min: float = 10.0,
    t_min: float = 0.707,
    smooth: bool = False,
) -> dict[str, np.ndarray]:
    """Compute leave-one-tile-out JK (m, c1, R_tot, R_gamma, R_sel, n_eff) for Metacal."""
    w_ns = _smooth_sigmoid_weight(mc["s2n_noshear"], mc["trat_noshear"], mc["ok_noshear"], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_1p = _smooth_sigmoid_weight(mc["s2n_1p"], mc["trat_1p"], mc["ok_1p"], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_1m = _smooth_sigmoid_weight(mc["s2n_1m"], mc["trat_1m"], mc["ok_1m"], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_2p = _smooth_sigmoid_weight(mc["s2n_2p"], mc["trat_2p"], mc["ok_2p"], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_2m = _smooth_sigmoid_weight(mc["s2n_2m"], mc["trat_2m"], mc["ok_2m"], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_gp = _smooth_sigmoid_weight(mc["s2n_gp"], mc["trat_gp"], mc["ok_gp"], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_gm = _smooth_sigmoid_weight(mc["s2n_gm"], mc["trat_gm"], mc["ok_gm"], snr_min=snr_min, t_min=t_min, smooth=smooth)

    e1_ns = np.where(np.isfinite(mc["e1_noshear"]), mc["e1_noshear"], 0.0)
    e2_ns = np.where(np.isfinite(mc["e2_noshear"]), mc["e2_noshear"], 0.0)
    e1_1p = np.where(np.isfinite(mc["e1_1p"]), mc["e1_1p"], 0.0)
    e1_1m = np.where(np.isfinite(mc["e1_1m"]), mc["e1_1m"], 0.0)
    e2_2p = np.where(np.isfinite(mc["e2_2p"]), mc["e2_2p"], 0.0)
    e2_2m = np.where(np.isfinite(mc["e2_2m"]), mc["e2_2m"], 0.0)
    e1_gp = np.where(np.isfinite(mc["e1_gp"]), mc["e1_gp"], 0.0)
    e1_gm = np.where(np.isfinite(mc["e1_gm"]), mc["e1_gm"], 0.0)

    r_gamma_obj = 0.5 * ((e1_1p - e1_1m) + (e2_2p - e2_2m)) / 0.02
    ok_rg = mc["ok_1p"] & mc["ok_1m"] & mc["ok_2p"] & mc["ok_2m"] & np.isfinite(r_gamma_obj)
    r_gamma_obj = np.where(ok_rg, r_gamma_obj, 0.0)
    w_rg = np.where(ok_rg, w_ns, 0.0)

    out = {k: np.empty(N_TILES, dtype=np.float64) for k in ("m", "c1", "r_tot", "r_gamma", "r_sel", "n_eff")}
    for t in range(N_TILES):
        sub = sel_mask & (tile_ids != t)
        sw_ns = float(np.sum(w_ns[sub]))
        sw_rg = float(np.sum(w_rg[sub]))
        sw_1p = float(np.sum(w_1p[sub]))
        sw_1m = float(np.sum(w_1m[sub]))
        sw_2p = float(np.sum(w_2p[sub]))
        sw_2m = float(np.sum(w_2m[sub]))
        sw_gp = float(np.sum(w_gp[sub]))
        sw_gm = float(np.sum(w_gm[sub]))

        r_gamma = float(np.sum(w_rg[sub] * r_gamma_obj[sub])) / max(sw_rg, 1e-12)
        m1p = float(np.sum(w_1p[sub] * e1_ns[sub])) / max(sw_1p, 1e-12)
        m1m = float(np.sum(w_1m[sub] * e1_ns[sub])) / max(sw_1m, 1e-12)
        m2p = float(np.sum(w_2p[sub] * e2_ns[sub])) / max(sw_2p, 1e-12)
        m2m = float(np.sum(w_2m[sub] * e2_ns[sub])) / max(sw_2m, 1e-12)
        r_sel = 0.5 * ((m1p - m1m) + (m2p - m2m)) / 0.02
        r_tot = r_gamma + r_sel

        mean_gp = float(np.sum(w_gp[sub] * e1_gp[sub])) / max(sw_gp, 1e-12)
        mean_gm = float(np.sum(w_gm[sub] * e1_gm[sub])) / max(sw_gm, 1e-12)
        mean_ns = float(np.sum(w_ns[sub] * e1_ns[sub])) / max(sw_ns, 1e-12)
        g_est = (mean_gp - mean_gm) / (2.0 * max(r_tot, 1e-6))
        out["m"][t] = g_est / G_STEP_EXT - 1.0
        out["c1"][t] = mean_ns / max(r_tot, 1e-6)
        out["r_tot"][t] = r_tot
        out["r_gamma"][t] = r_gamma
        out["r_sel"][t] = r_sel
        sw2 = float(np.sum(w_ns[sub] ** 2))
        out["n_eff"][t] = (sw_ns * sw_ns) / max(sw2, 1e-12)
    return out


def eval_genshear_jk(
    gs_ns: dict[str, np.ndarray],
    gs_gp: dict[str, np.ndarray],
    gs_gm: dict[str, np.ndarray],
    gs_ns_unw: dict[str, np.ndarray],
    tile_ids: np.ndarray,
    sel_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute leave-one-tile-out JK (m, c1, R_tot, R_gamma, R_sel, n_eff) for genshear.

    Decomposes Stein `R_tot` into `R_gamma` (weighted average of unweighted-cut shear
    response) and `R_sel = R_tot - R_gamma` (smooth-weight selection response).
    """
    w_ns = gs_ns["w"]
    w_gp = gs_gp["w"]
    w_gm = gs_gm["w"]
    e1_ns = np.where(np.isfinite(gs_ns["e1"]), gs_ns["e1"], 0.0)
    e1_gp = np.where(np.isfinite(gs_gp["e1"]), gs_gp["e1"], 0.0)
    e1_gm = np.where(np.isfinite(gs_gm["e1"]), gs_gm["e1"], 0.0)
    r_tot_obj = np.where(np.isfinite(gs_ns["R"]), gs_ns["R"], 0.0)
    r_unw_obj = np.where(np.isfinite(gs_ns_unw["R"]), gs_ns_unw["R"], r_tot_obj)

    out = {k: np.empty(N_TILES, dtype=np.float64) for k in ("m", "c1", "r_tot", "r_gamma", "r_sel", "n_eff")}
    for t in range(N_TILES):
        sub = sel_mask & (tile_ids != t)
        sw_ns = float(np.sum(w_ns[sub]))
        sw_gp = float(np.sum(w_gp[sub]))
        sw_gm = float(np.sum(w_gm[sub]))

        r_tot = float(np.sum(w_ns[sub] * r_tot_obj[sub])) / max(sw_ns, 1e-12)
        r_gamma = float(np.sum(w_ns[sub] * r_unw_obj[sub])) / max(sw_ns, 1e-12)
        r_sel = r_tot - r_gamma

        mean_gp = float(np.sum(w_gp[sub] * e1_gp[sub])) / max(sw_gp, 1e-12)
        mean_gm = float(np.sum(w_gm[sub] * e1_gm[sub])) / max(sw_gm, 1e-12)
        mean_ns = float(np.sum(w_ns[sub] * e1_ns[sub])) / max(sw_ns, 1e-12)
        g_est = (mean_gp - mean_gm) / (2.0 * max(r_tot, 1e-6))
        out["m"][t] = g_est / G_STEP_EXT - 1.0
        out["c1"][t] = mean_ns / max(r_tot, 1e-6)
        out["r_tot"][t] = r_tot
        out["r_gamma"][t] = r_gamma
        out["r_sel"][t] = r_sel
        sw2 = float(np.sum(w_ns[sub] ** 2))
        out["n_eff"][t] = (sw_ns * sw_ns) / max(sw2, 1e-12)
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    tiles = select_20_diverse_cfis_tiles(t0)

    # Load strictly Euclid DR1 Wide North galaxy morphology (zero Q1!)
    b9 = np.load(BURST9_NPZ, allow_pickle=True)
    n_pairs_per_tile = N_PAIRS_PER_TILE_BIN * len(SOURCE_BINS)
    n_pairs_total = N_TILES * n_pairs_per_tile
    n_obj = 2 * n_pairs_total

    log(f"Extracting {n_pairs_total:,} noise-replaced uberseg real-sky stamps across {N_TILES} tiles in parallel...", t0)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        tile_stamps_list = list(
            ex.map(
                extract_tile_sky_stamps,
                tiles,
                [n_pairs_per_tile] * N_TILES,
                [SEED + 1000 + it for it in range(N_TILES)],
            )
        )
    sky_stamps = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    sigma_sky = np.empty(n_obj, dtype=np.float64)
    px_scale = np.empty(n_obj, dtype=np.float64)
    tile_ids = np.empty(n_obj, dtype=np.int32)
    bin_ids = np.empty(n_obj, dtype=np.int32)
    flux = np.empty(n_obj, dtype=np.float64)
    hlr = np.empty(n_obj, dtype=np.float64)
    n_sersic = np.empty(n_obj, dtype=np.float64)
    e1 = np.empty(n_obj, dtype=np.float64)
    e2 = np.empty(n_obj, dtype=np.float64)
    dx_sub = np.empty(n_obj, dtype=np.float64)
    dy_sub = np.empty(n_obj, dtype=np.float64)
    t_psf = np.empty(n_obj, dtype=np.float64)
    e1_psf = np.empty(n_obj, dtype=np.float64)
    e2_psf = np.empty(n_obj, dtype=np.float64)
    grad_subset = np.zeros(n_obj, dtype=bool)

    cursor = 0
    for it, tinfo in enumerate(tiles):
        st_tile, sig_t = tile_stamps_list[it]
        sc_t = float(tinfo["px_scale"])
        fwhm_t = float(tinfo["iqfinal"])
        t_psf_t = 2.0 * (fwhm_t / 2.35482) ** 2
        st_idx = 0
        for ib, sbin in enumerate(SOURCE_BINS):
            hlr_pool = np.asarray(b9[f"dr1_{sbin}_hlr"], dtype=np.float64)
            n_pool = np.asarray(b9[f"dr1_{sbin}_n"], dtype=np.float64)
            e_pool = np.asarray(b9[f"dr1_{sbin}_e"], dtype=np.float64)
            snr_pool = np.asarray(b9[f"dr1_{sbin}_snr"], dtype=np.float64)
            ok_p = np.isfinite(hlr_pool) & np.isfinite(n_pool) & np.isfinite(e_pool) & np.isfinite(snr_pool) & (hlr_pool > 0.05) & (snr_pool > 5.0)
            valid_idx = np.where(ok_p)[0]
            pick = rng.choice(valid_idx, size=N_PAIRS_PER_TILE_BIN, replace=True)

            for ip, pi in enumerate(pick):
                hlr_g = float(np.clip(hlr_pool[pi], 0.12, 1.8))
                n_g = float(np.clip(n_pool[pi], 0.5, 4.0))
                e_mag = float(np.clip(e_pool[pi], 0.0, 0.70))
                theta_e = float(rng.uniform(0.0, math.pi))
                e1_g = e_mag * math.cos(2.0 * theta_e)
                e2_g = e_mag * math.sin(2.0 * theta_e)
                snr_g = float(np.clip(snr_pool[pi], 8.0, 250.0))
                # Approximate flux from Euclid DR1 SNR & effective PSF+gal area
                r_eff_px = math.hypot(hlr_g, 0.5 * fwhm_t) / sc_t
                n_eff_pix = 4.0 * math.pi * (r_eff_px ** 2)
                flx_g = snr_g * sig_t * math.sqrt(max(n_eff_pix, 4.0))

                dx0 = float(rng.uniform(-0.5, 0.5))
                dy0 = float(rng.uniform(-0.5, 0.5))
                ep1 = float(rng.normal(0.0, 0.025))
                ep2 = float(rng.normal(0.0, 0.025))

                # 90-deg CRN pair on the EXACT same sky background stamp
                for rot_sign in (1.0, -1.0):
                    sky_stamps[cursor] = st_tile[st_idx]
                    sigma_sky[cursor] = sig_t
                    px_scale[cursor] = sc_t
                    tile_ids[cursor] = it
                    bin_ids[cursor] = ib
                    flux[cursor] = flx_g
                    hlr[cursor] = hlr_g
                    n_sersic[cursor] = n_g
                    e1[cursor] = rot_sign * e1_g
                    e2[cursor] = rot_sign * e2_g
                    dx_sub[cursor] = dx0
                    dy_sub[cursor] = dy0
                    t_psf[cursor] = t_psf_t
                    e1_psf[cursor] = ep1
                    e2_psf[cursor] = ep2
                    if ip < N_GRAD_PAIRS_PER_TILE_BIN:
                        grad_subset[cursor] = True
                    cursor += 1
                st_idx += 1

    log(f"Rendering {n_obj:,} galaxies x 3 arms (ns, +g1, -g1) on {N_WORKERS} workers...", t0)
    chunk = max(1, (n_obj + N_WORKERS - 1) // N_WORKERS)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1 = min(n_obj, s0 + chunk)
        tasks.append(
            (
                s0,
                flux[s0:s1],
                hlr[s0:s1],
                n_sersic[s0:s1],
                e1[s0:s1],
                e2[s0:s1],
                dx_sub[s0:s1],
                dy_sub[s0:s1],
                t_psf[s0:s1],
                e1_psf[s0:s1],
                e2_psf[s0:s1],
                sky_stamps[s0:s1],
                px_scale[s0:s1],
            )
        )
    psfs = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    imgs_ns = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gp = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_gm = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for s0, part in ex.map(_render_chunk, tasks):
            n_c = len(part["psfs"])
            psfs[s0 : s0 + n_c] = part["psfs"]
            imgs_ns[s0 : s0 + n_c] = part["ns"]
            imgs_gp[s0 : s0 + n_c] = part["gp"]
            imgs_gm[s0 : s0 + n_c] = part["gm"]
    log("Rendered all base Balrog stamps!", t0)

    # Decoupled 0.02" centroid scatter for genshear (identical across all sky perturbation arms)
    dx_cen = dx_sub + rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC / px_scale)
    dy_cen = dy_sub + rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC / px_scale)
    obj_seeds = np.arange(10_000, 10_000 + n_obj, dtype=np.uint64)

    # =========================================================================
    # PART A: Uniform sky-pedestal ladder delta_b_img in {-0.05,-0.02,0,+0.02,+0.05}
    # =========================================================================
    est_names = ("gs_0.4_smooth", "gs_0.4_unw", "mcal_0.707", "mcal_0.707_smooth", "mcal_0.5")
    subsets = {"all": np.ones(n_obj, dtype=bool)}
    for ib, sbin in enumerate(SOURCE_BINS):
        subsets[sbin] = bin_ids == ib

    jk_store: dict[str, dict[str, dict[str, np.ndarray]]] = {
        est: {
            sub: {
                k: np.empty((N_TILES, len(PEDESTAL_LEVELS)), dtype=np.float64)
                for k in ("m", "c1", "r_tot", "r_gamma", "r_sel", "n_eff")
            }
            for sub in subsets
        }
        for est in est_names
    }

    # Also cache zero-level results on grad_subset for Part B
    grad_zero_cache: dict[str, dict[str, np.ndarray]] = {}

    for il, lvl in enumerate(PEDESTAL_LEVELS):
        log(f"[Part A] Level {il+1}/{len(PEDESTAL_LEVELS)}: delta_b_img = {lvl:+.3f} sigma...", t0)
        ped = (lvl * sigma_sky).astype(np.float32)[:, None, None]
        ns_l = imgs_ns + ped
        gp_l = imgs_gp + ped
        gm_l = imgs_gm + ped

        # 1. Decoupled genshear: smooth (delta=0.25) and near-binary unweighted (delta=0.02)
        gs_sm_ns = run_genshear_arm(ns_l, psfs, dx_cen, dy_cen, sigma_sky, px_scale, obj_seeds, snr_range=(12.5, 500.0), size_range=(0.40, 9.0), delta=0.25)
        gs_sm_gp = run_genshear_arm(gp_l, psfs, dx_cen, dy_cen, sigma_sky, px_scale, obj_seeds, snr_range=(12.5, 500.0), size_range=(0.40, 9.0), delta=0.25)
        gs_sm_gm = run_genshear_arm(gm_l, psfs, dx_cen, dy_cen, sigma_sky, px_scale, obj_seeds, snr_range=(12.5, 500.0), size_range=(0.40, 9.0), delta=0.25)

        gs_un_ns = run_genshear_arm(ns_l, psfs, dx_cen, dy_cen, sigma_sky, px_scale, obj_seeds, snr_range=(10.0, 500.0), size_range=(0.40, 9.0), delta=0.02)
        gs_un_gp = run_genshear_arm(gp_l, psfs, dx_cen, dy_cen, sigma_sky, px_scale, obj_seeds, snr_range=(10.0, 500.0), size_range=(0.40, 9.0), delta=0.02)
        gs_un_gm = run_genshear_arm(gm_l, psfs, dx_cen, dy_cen, sigma_sky, px_scale, obj_seeds, snr_range=(10.0, 500.0), size_range=(0.40, 9.0), delta=0.02)

        # 2. Metacal 5-branch + gp/gm
        mc_l = run_metacal_parallel(ns_l, gp_l, gm_l, psfs, dx_sub, dy_sub, sigma_sky, px_scale, obj_seeds)

        for sname, smask in subsets.items():
            res_gs_sm = eval_genshear_jk(gs_sm_ns, gs_sm_gp, gs_sm_gm, gs_un_ns, tile_ids, smask)
            res_gs_un = eval_genshear_jk(gs_un_ns, gs_un_gp, gs_un_gm, gs_un_ns, tile_ids, smask)
            res_mc_707 = eval_metacal_jk(mc_l, tile_ids, smask, snr_min=10.0, t_min=0.707, smooth=False)
            res_mc_sm = eval_metacal_jk(mc_l, tile_ids, smask, snr_min=12.5, t_min=0.707, smooth=True)
            res_mc_5 = eval_metacal_jk(mc_l, tile_ids, smask, snr_min=10.0, t_min=0.50, smooth=False)
            for ename, rdict in (
                ("gs_0.4_smooth", res_gs_sm),
                ("gs_0.4_unw", res_gs_un),
                ("mcal_0.707", res_mc_707),
                ("mcal_0.707_smooth", res_mc_sm),
                ("mcal_0.5", res_mc_5),
            ):
                for k in ("m", "c1", "r_tot", "r_gamma", "r_sel", "n_eff"):
                    jk_store[ename][sname][k][:, il] = rdict[k]

        if abs(lvl) < 1e-12:
            grad_zero_cache["gs_0.4_smooth"] = eval_genshear_jk(gs_sm_ns, gs_sm_gp, gs_sm_gm, gs_un_ns, tile_ids, grad_subset)
            grad_zero_cache["mcal_0.707"] = eval_metacal_jk(mc_l, tile_ids, grad_subset, snr_min=10.0, t_min=0.707, smooth=False)

    # Summarize Part A pedestal slopes
    part_a_results: dict[str, dict[str, dict[str, object]]] = {}
    for ename in est_names:
        part_a_results[ename] = {}
        for sname in subsets:
            d = jk_store[ename][sname]
            summ = summarize_paired_pedestal_slope(
                d["m"], d["r_tot"], d["r_gamma"], d["r_sel"], d["n_eff"], PEDESTAL_LEVELS
            )
            part_a_results[ename][sname] = {
                "levels_sigma": list(summ.levels_sigma),
                "m_by_level": list(summ.m_by_level),
                "dm_vs_zero": list(summ.dm_vs_zero),
                "dm_vs_zero_err": list(summ.dm_vs_zero_err),
                "r_tot_by_level": list(summ.r_tot_by_level),
                "r_gamma_by_level": list(summ.r_gamma_by_level),
                "r_sel_by_level": list(summ.r_sel_by_level),
                "n_eff_by_level": list(summ.n_eff_by_level),
                "dm_db_slope": summ.dm_db_slope,
                "dm_db_slope_err": summ.dm_db_slope_err,
                "d2m_db2_curv": summ.d2m_db2_curv,
                "d2m_db2_curv_err": summ.d2m_db2_curv_err,
                "dln_neff_db": summ.dln_neff_db,
                "dln_neff_db_err": summ.dln_neff_db_err,
                "dln_rtot_db": summ.dln_rtot_db,
                "dln_rtot_db_err": summ.dln_rtot_db_err,
                "dln_rgamma_db": summ.dln_rgamma_db,
                "dln_rgamma_db_err": summ.dln_rgamma_db_err,
                "drsel_db": summ.drsel_db,
                "drsel_db_err": summ.drsel_db_err,
            }
        sa = part_a_results[ename]["all"]
        log(
            f"  [Part A {ename:17s}] dm/db = {sa['dm_db_slope']:+.4f} +/- {sa['dm_db_slope_err']:.4f} /sig | "
            f"dln(n)/db = {sa['dln_neff_db']:+.2f} | dln(R)/db = {sa['dln_rtot_db']:+.2f} | "
            f"d2m/db2 = {sa['d2m_db2_curv']:+.2f} +/- {sa['d2m_db2_curv_err']:.2f}",
            t0,
        )

    # =========================================================================
    # PART B: Local sky-gradient & quadrupole/isotropic curvature perturbations
    # =========================================================================
    idx_g = np.where(grad_subset)[0]
    n_g = idx_g.size
    log(f"[Part B] Running 6 gradient/curvature arms on {n_g // 2:,} 90-deg CRN pairs...", t0)
    base_ns_g = imgs_ns[idx_g]
    base_gp_g = imgs_gp[idx_g]
    base_gm_g = imgs_gm[idx_g]
    psfs_g = psfs[idx_g]
    dx_sub_g = dx_sub[idx_g]
    dy_sub_g = dy_sub[idx_g]
    dx_cen_g = dx_cen[idx_g]
    dy_cen_g = dy_cen[idx_g]
    sig_g = sigma_sky[idx_g]
    sc_g = px_scale[idx_g]
    tids_g = tile_ids[idx_g]
    seeds_g = obj_seeds[idx_g]
    all_g = np.ones(n_g, dtype=bool)

    pert_specs = {
        "grad_pos": dict(grad_x_sigma_per_arcsec=+GRAD_AMP),
        "grad_neg": dict(grad_x_sigma_per_arcsec=-GRAD_AMP),
        "quad_pos": dict(quad_e1_sigma_per_arcsec2=+QUAD_AMP),
        "quad_neg": dict(quad_e1_sigma_per_arcsec2=-QUAD_AMP),
        "iso_pos": dict(iso_curv_sigma_per_arcsec2=+ISO_AMP),
        "iso_neg": dict(iso_curv_sigma_per_arcsec2=-ISO_AMP),
    }
    # Unit perturbation templates scaled by per-object sigma_sky (nominal pixel scale)
    arm_res: dict[str, dict[str, dict[str, np.ndarray]]] = {"gs_0.4_smooth": {}, "mcal_0.707": {}}
    for pname, kw in pert_specs.items():
        log(f"  [Part B] Arm {pname}...", t0)
        tmpl = make_sky_perturbation_stamp(STAMP_SIZE, STAMP_SIZE, 1.0, pixel_scale=PIXEL_SCALE_NOMINAL, **kw).astype(np.float32)
        p_arr = sig_g.astype(np.float32)[:, None, None] * tmpl[None, :, :]
        ns_p = base_ns_g + p_arr
        gp_p = base_gp_g + p_arr
        gm_p = base_gm_g + p_arr

        gs_sm_ns = run_genshear_arm(ns_p, psfs_g, dx_cen_g, dy_cen_g, sig_g, sc_g, seeds_g, snr_range=(12.5, 500.0), size_range=(0.40, 9.0), delta=0.25)
        gs_sm_gp = run_genshear_arm(gp_p, psfs_g, dx_cen_g, dy_cen_g, sig_g, sc_g, seeds_g, snr_range=(12.5, 500.0), size_range=(0.40, 9.0), delta=0.25)
        gs_sm_gm = run_genshear_arm(gm_p, psfs_g, dx_cen_g, dy_cen_g, sig_g, sc_g, seeds_g, snr_range=(12.5, 500.0), size_range=(0.40, 9.0), delta=0.25)
        arm_res["gs_0.4_smooth"][pname] = eval_genshear_jk(gs_sm_ns, gs_sm_gp, gs_sm_gm, gs_sm_ns, tids_g, all_g)

        mc_p = run_metacal_parallel(ns_p, gp_p, gm_p, psfs_g, dx_sub_g, dy_sub_g, sig_g, sc_g, seeds_g)
        arm_res["mcal_0.707"][pname] = eval_metacal_jk(mc_p, tids_g, all_g, snr_min=10.0, t_min=0.707, smooth=False)

    part_b_results: dict[str, dict[str, float]] = {}
    for ename in ("gs_0.4_smooth", "mcal_0.707"):
        # Tangential shear around lens along +x axis is gamma_t = -e_1 / R = -c1
        z_c = grad_zero_cache[ename]
        ar = arm_res[ename]
        gc_resp = summarize_gradient_curvature_response(
            gt_zero_jk=-z_c["c1"],
            m_zero_jk=z_c["m"],
            gt_grad_pos_jk=-ar["grad_pos"]["c1"],
            gt_grad_neg_jk=-ar["grad_neg"]["c1"],
            m_grad_pos_jk=ar["grad_pos"]["m"],
            m_grad_neg_jk=ar["grad_neg"]["m"],
            grad_amp=GRAD_AMP,
            gt_quad_pos_jk=-ar["quad_pos"]["c1"],
            gt_quad_neg_jk=-ar["quad_neg"]["c1"],
            m_quad_pos_jk=ar["quad_pos"]["m"],
            m_quad_neg_jk=ar["quad_neg"]["m"],
            quad_amp=QUAD_AMP,
            gt_iso_pos_jk=-ar["iso_pos"]["c1"],
            gt_iso_neg_jk=-ar["iso_neg"]["c1"],
            m_iso_pos_jk=ar["iso_pos"]["m"],
            m_iso_neg_jk=ar["iso_neg"]["m"],
            iso_amp=ISO_AMP,
        )
        part_b_results[ename] = {
            "dgt_dcq": gc_resp.dgt_dcq,
            "dgt_dcq_err": gc_resp.dgt_dcq_err,
            "dm_dcq": gc_resp.dm_dcq,
            "dm_dcq_err": gc_resp.dm_dcq_err,
            "dgt_dgx2": gc_resp.dgt_dgx2,
            "dgt_dgx2_err": gc_resp.dgt_dgx2_err,
            "dgt_dgx_linear": gc_resp.dgt_dgx_linear,
            "dgt_dgx_linear_err": gc_resp.dgt_dgx_linear_err,
            "dm_dgx2": gc_resp.dm_dgx2,
            "dm_dgx2_err": gc_resp.dm_dgx2_err,
            "dgt_dciso": gc_resp.dgt_dciso,
            "dgt_dciso_err": gc_resp.dgt_dciso_err,
            "dm_dciso": gc_resp.dm_dciso,
            "dm_dciso_err": gc_resp.dm_dciso_err,
        }
        log(
            f"  [Part B {ename:14s}] dgt/dcQ = {gc_resp.dgt_dcq:+.4f} +/- {gc_resp.dgt_dcq_err:.4f} | "
            f"dgt/dgx2 = {gc_resp.dgt_dgx2:+.4f} +/- {gc_resp.dgt_dgx2_err:.4f} | "
            f"dgt/dgx_lin(null) = {gc_resp.dgt_dgx_linear:+.4f} +/- {gc_resp.dgt_dgx_linear_err:.4f}",
            t0,
        )

    payload = {
        "meta": {
            "burst": "delta-burst26-stage1",
            "sign_convention": SIGN_CONVENTION_NOTE,
            "n_tiles": N_TILES,
            "n_pairs_total": n_pairs_total,
            "n_pairs_per_bin": N_TILES * N_PAIRS_PER_TILE_BIN,
            "n_grad_pairs_total": int(n_g // 2),
            "pedestal_levels_sigma": list(PEDESTAL_LEVELS),
            "grad_amp_sigma_per_arcsec": GRAD_AMP,
            "quad_amp_sigma_per_arcsec2": QUAD_AMP,
            "iso_amp_sigma_per_arcsec2": ISO_AMP,
            "tiles": [t["name"] for t in tiles],
            "iqfinal_range": [min(float(t["iqfinal"]) for t in tiles), max(float(t["iqfinal"]) for t in tiles)],
            "morphology_source": "Euclid DR1 Wide North MER/VIS (burst9_dr1_empirical_samples.npz, zero Q1)",
            "blinding": "HARD BLINDING WALL: strictly injected Balrog mocks on real UNIONS sky; zero real galaxy shear.",
            "walltime_s": round(time.time() - t0, 1),
        },
        "part_a_pedestal_slopes": part_a_results,
        "part_b_gradient_curvature": part_b_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} kB)", t0)


if __name__ == "__main__":
    main()
