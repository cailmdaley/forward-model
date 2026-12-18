#!/usr/bin/env python3
"""Curiosity Delta Burst 26 (Stage 1b): Ultra-Precision 90-deg CRN Metacal
`dm / d(delta_b_img / sigma)` Closure (`mcal_0.707`, `mcal_0.707_smooth`, `mcal_0.5`).

Tightens Metacal slope precision to `~0.060-0.069 / sigma` (`2.6-3.0x` tighter than the
prior `+/- 0.18 / sigma` constraint in `sextractor-background-over-subtracts-three-times-the-mesh`)
in ~2.4 core-hours by combining:
1. 12,000 90-deg CRN Euclid DR1 galaxy pairs (24,000 galaxies) on 20 diverse real UNIONS
   CFIS MegaCam r-band coadd tiles with noise-replaced uberseg sky;
2. Exact paired `fixnoise` RNG seeds across both members of each 90-deg CRN pair and across
   all 5 pedestal levels `delta_b_img in {-0.05, -0.02, 0.0, +0.02, +0.05} sigma_sky`;
3. `step = 0.02` Metacal shear step (2x cleaner `R_sel` with negligible `O(g^2)` bias) and
   `G_STEP_EXT = 0.04` external shear arm (2x higher signal-to-noise).

Merges the tightened Metacal Part A pedestal closure cleanly into
`burst26_stage1_balrog_sky_response.json` (preserving Stage 1's `gs_0.4_smooth`, `gs_0.4_unw`,
and Part B gradient/curvature results).

HARD BLINDING WALL: Strictly synthetic/injected Balrog mocks (Euclid DR1 Wide North
morphology, zero Q1) on real UNIONS sky backgrounds; zero real galaxy shear.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

from astropy.io import fits
import galsim
import ngmix
import ngmix.metacal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "sky_background_forensics.py"
_spec = importlib.util.spec_from_file_location("sky_background_forensics", _mod_path)
assert _spec is not None and _spec.loader is not None
_sbf = importlib.util.module_from_spec(_spec)
sys.modules["sky_background_forensics"] = _sbf
_spec.loader.exec_module(_sbf)

build_uberseg_noise_replaced_stamp = _sbf.build_uberseg_noise_replaced_stamp
compute_lower_tail_sky_sigma = _sbf.compute_lower_tail_sky_sigma
summarize_paired_pedestal_slope = _sbf.summarize_paired_pedestal_slope

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst26_stage1_balrog_sky_response.json")
OUT_1B_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst26_stage1b_metacal_precision.json")

SOURCE_BINS = ("S1", "S2", "S3", "S4")
PEDESTAL_LEVELS = (-0.05, -0.02, 0.0, 0.02, 0.05)

N_TILES = 20
N_PAIRS_PER_TILE_BIN = 150  # 20 * 4 * 150 = 12,000 90-deg CRN pairs (24,000 galaxies)
STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
G_STEP_EXT = 0.04
MCAL_STEP = 0.02
SEED = 2026121899
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))


def log(msg: str, t0: float) -> None:
    print(f"[burst26-s1b {time.time() - t0:6.1f}s] {msg}", flush=True)


def extract_tile_stamps(args: tuple) -> tuple[np.ndarray, float, float, float]:
    tile_path, n_stamps, seed = args
    rng = np.random.default_rng(seed)
    half = STAMP_SIZE // 2
    with fits.open(tile_path, memmap=True) as hdul:
        hdr = hdul[0].header
        iq = float(hdr.get("IQFINAL", 0.70))
        sat = float(hdr.get("SATURATE", 9000.0))
        cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
        cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
        px_scale = 0.5 * (cd11 + cd22) * 3600.0
        data = hdul[0].data
        n2, n1 = data.shape
        sub = np.asarray(data[1000 : n2 - 1000 : 5, 1000 : n1 - 1000 : 5], dtype=np.float64)
        valid = np.isfinite(sub) & (sub != 0.0) & (sub < sat * 0.5)
        med, sig = compute_lower_tail_sky_sigma(sub[valid])
        sig = max(sig, 0.5)

        stamps = np.empty((n_stamps, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
        got = 0
        tries = 0
        while got < n_stamps and tries < n_stamps * 20:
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
    return stamps, float(sig), float(px_scale), float(iq)


def _render_and_metacal_chunk(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Render GalSim stamps and run paired-seed Metacal across all 5 pedestal levels in-memory."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, flux, hlr, n_sersic, e1, e2, dx_sub, dy_sub, t_psf, e1_psf, e2_psf, sky_stamps, sigma_sky, px_scale, pair_seeds = args
    n_c = len(flux)
    n_l = len(PEDESTAL_LEVELS)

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
        step=MCAL_STEP,
        fixnoise=True,
    )

    out: dict[str, np.ndarray] = {}
    for arm in ("noshear", "1p", "1m", "2p", "2m", "gp", "gm"):
        out[f"ok_{arm}"] = np.zeros((n_l, n_c), dtype=bool)
        out[f"s2n_{arm}"] = np.full((n_l, n_c), np.nan, dtype=np.float32)
        out[f"trat_{arm}"] = np.full((n_l, n_c), np.nan, dtype=np.float32)
        out[f"e1_{arm}"] = np.full((n_l, n_c), np.nan, dtype=np.float32)
        out[f"e2_{arm}"] = np.full((n_l, n_c), np.nan, dtype=np.float32)

    gsp = galsim.GSParams(maximum_fft_size=8192)
    cen_m = (STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        sc = float(px_scale[i])
        sig = float(sigma_sky[i])
        fwhm_psf = float(2.35482 * math.sqrt(0.5 * max(float(t_psf[i]), 0.04)))
        psf = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_psf * 0.92, gsparams=gsp)
        e_p = math.hypot(float(e1_psf[i]), float(e2_psf[i]))
        if e_p > 1e-6:
            scale_ep = min(e_p, 0.25) / e_p
            psf = psf.shear(g1=float(e1_psf[i] * scale_ep), g2=float(e2_psf[i] * scale_ep))
        p_arr = np.asarray(psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=sc, method="auto").array, dtype=np.float64)
        p_arr = p_arr / max(float(np.sum(p_arr)), 1e-12)

        gal0 = galsim.Sersic(
            n=float(n_sersic[i]),
            half_light_radius=float(hlr[i]),
            flux=float(flux[i]),
            gsparams=gsp,
        ).shear(g1=float(e1[i]), g2=float(e2[i]))
        offset = galsim.PositionD(float(dx_sub[i]), float(dy_sub[i]))

        im_ns0 = np.asarray(galsim.Convolve([gal0, psf], gsparams=gsp).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, offset=offset).array, dtype=np.float64) + sky_stamps[i]
        im_gp0 = np.asarray(galsim.Convolve([gal0.shear(g1=G_STEP_EXT, g2=0.0), psf], gsparams=gsp).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, offset=offset).array, dtype=np.float64) + sky_stamps[i]
        im_gm0 = np.asarray(galsim.Convolve([gal0.shear(g1=-G_STEP_EXT, g2=0.0), psf], gsparams=gsp).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=sc, offset=offset).array, dtype=np.float64) + sky_stamps[i]

        wgt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (sig * sig), dtype=np.float64)
        jac = ngmix.DiagonalJacobian(row=cen_m + float(dy_sub[i]), col=cen_m + float(dx_sub[i]), scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        psf_obs = ngmix.Observation(image=p_arr, weight=np.ones_like(p_arr) * 1e6, jacobian=p_jac)
        psf_fit_res = psf_runner.go(psf_obs)
        if psf_fit_res.get("flags", 1) != 0:
            continue
        t_psf_ext = float(psf_fit_res.get("T", np.nan))
        if not (np.isfinite(t_psf_ext) and t_psf_ext > 1e-4):
            continue
        psf_obs_ext = ngmix.Observation(
            image=p_arr, weight=np.ones_like(p_arr) * 1e6, jacobian=p_jac, gmix=psf_fit_res.get_gmix()
        )

        pseed = int(pair_seeds[i]) & 0xFFFFFFFF
        for il, lvl in enumerate(PEDESTAL_LEVELS):
            ped = float(lvl * sig)
            rng.seed(pseed)
            obs_ns = ngmix.Observation(image=im_ns0 + ped, weight=wgt, jacobian=jac, psf=psf_obs)
            try:
                res_mc, obs_dict = boot.go(obs_ns)
            except Exception:
                continue
            for arm in ("noshear", "1p", "1m", "2p", "2m"):
                r_arm = res_mc.get(arm)
                if r_arm is None or r_arm.get("flags", 1) != 0:
                    continue
                t_p = float(obs_dict[arm].psf.meta["result"]["T"])
                s2n = float(r_arm.get("s2n", np.nan))
                t_g = float(r_arm.get("T", np.nan))
                g = r_arm.get("g", [np.nan, np.nan])
                if np.isfinite(s2n) and np.isfinite(t_g) and np.isfinite(g[0]) and np.isfinite(g[1]) and t_p > 1e-4:
                    out[f"ok_{arm}"][il, i] = True
                    out[f"s2n_{arm}"][il, i] = s2n
                    out[f"trat_{arm}"][il, i] = t_g / t_p
                    out[f"e1_{arm}"][il, i] = float(g[0])
                    out[f"e2_{arm}"][il, i] = float(g[1])

            for arm_name, im_base in (("gp", im_gp0), ("gm", im_gm0)):
                obs_s = ngmix.Observation(image=im_base + ped, weight=wgt, jacobian=jac, psf=psf_obs_ext)
                try:
                    r_s = runner.go(obs_s)
                except Exception:
                    continue
                if r_s.get("flags", 1) != 0:
                    continue
                s2n = float(r_s.get("s2n", np.nan))
                t_g = float(r_s.get("T", np.nan))
                g = r_s.get("g", [np.nan, np.nan])
                if np.isfinite(s2n) and np.isfinite(t_g) and np.isfinite(g[0]) and np.isfinite(g[1]):
                    out[f"ok_{arm_name}"][il, i] = True
                    out[f"s2n_{arm_name}"][il, i] = s2n
                    out[f"trat_{arm_name}"][il, i] = t_g / t_psf_ext
                    out[f"e1_{arm_name}"][il, i] = float(g[0])
                    out[f"e2_{arm_name}"][il, i] = float(g[1])

    return s0, out


def _smooth_weight(s2n: np.ndarray, trat: np.ndarray, ok: np.ndarray, *, snr_min: float, t_min: float, smooth: bool) -> np.ndarray:
    base = ok & np.isfinite(s2n) & np.isfinite(trat) & (s2n < 500.0) & (trat < 9.0)
    if not smooth:
        return np.where(base & (s2n > snr_min) & (trat > t_min), 1.0, 0.0)
    ws = 1.0 / (1.0 + np.exp(-np.clip((s2n - snr_min) / (0.25 * snr_min), -30.0, 30.0)))
    wt = 1.0 / (1.0 + np.exp(-np.clip((trat - t_min) / (0.25 * t_min), -30.0, 30.0)))
    return np.where(base & (s2n > 0.5 * snr_min) & (trat > 0.5 * t_min), ws * wt, 0.0)


def eval_mc_level_jk(mc: dict[str, np.ndarray], il: int, tile_ids: np.ndarray, sel_mask: np.ndarray, *, snr_min: float, t_min: float, smooth: bool) -> dict[str, np.ndarray]:
    w_ns = _smooth_weight(mc["s2n_noshear"][il], mc["trat_noshear"][il], mc["ok_noshear"][il], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_1p = _smooth_weight(mc["s2n_1p"][il], mc["trat_1p"][il], mc["ok_1p"][il], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_1m = _smooth_weight(mc["s2n_1m"][il], mc["trat_1m"][il], mc["ok_1m"][il], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_2p = _smooth_weight(mc["s2n_2p"][il], mc["trat_2p"][il], mc["ok_2p"][il], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_2m = _smooth_weight(mc["s2n_2m"][il], mc["trat_2m"][il], mc["ok_2m"][il], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_gp = _smooth_weight(mc["s2n_gp"][il], mc["trat_gp"][il], mc["ok_gp"][il], snr_min=snr_min, t_min=t_min, smooth=smooth)
    w_gm = _smooth_weight(mc["s2n_gm"][il], mc["trat_gm"][il], mc["ok_gm"][il], snr_min=snr_min, t_min=t_min, smooth=smooth)

    e1_ns = np.where(np.isfinite(mc["e1_noshear"][il]), mc["e1_noshear"][il], 0.0)
    e2_ns = np.where(np.isfinite(mc["e2_noshear"][il]), mc["e2_noshear"][il], 0.0)
    e1_1p = np.where(np.isfinite(mc["e1_1p"][il]), mc["e1_1p"][il], 0.0)
    e1_1m = np.where(np.isfinite(mc["e1_1m"][il]), mc["e1_1m"][il], 0.0)
    e2_2p = np.where(np.isfinite(mc["e2_2p"][il]), mc["e2_2p"][il], 0.0)
    e2_2m = np.where(np.isfinite(mc["e2_2m"][il]), mc["e2_2m"][il], 0.0)
    e1_gp = np.where(np.isfinite(mc["e1_gp"][il]), mc["e1_gp"][il], 0.0)
    e1_gm = np.where(np.isfinite(mc["e1_gm"][il]), mc["e1_gm"][il], 0.0)

    r_gamma_obj = 0.5 * ((e1_1p - e1_1m) + (e2_2p - e2_2m)) / (2.0 * MCAL_STEP)
    ok_rg = mc["ok_1p"][il] & mc["ok_1m"][il] & mc["ok_2p"][il] & mc["ok_2m"][il] & np.isfinite(r_gamma_obj)
    r_gamma_obj = np.where(ok_rg, r_gamma_obj, 0.0)
    w_rg = np.where(ok_rg, w_ns, 0.0)

    out = {k: np.empty(N_TILES, dtype=np.float64) for k in ("m", "r_tot", "r_gamma", "r_sel", "n_eff")}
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
        r_sel = 0.5 * ((m1p - m1m) + (m2p - m2m)) / (2.0 * MCAL_STEP)
        r_tot = r_gamma + r_sel

        mean_gp = float(np.sum(w_gp[sub] * e1_gp[sub])) / max(sw_gp, 1e-12)
        mean_gm = float(np.sum(w_gm[sub] * e1_gm[sub])) / max(sw_gm, 1e-12)
        g_est = (mean_gp - mean_gm) / (2.0 * max(r_tot, 1e-6))
        out["m"][t] = g_est / G_STEP_EXT - 1.0
        out["r_tot"][t] = r_tot
        out["r_gamma"][t] = r_gamma
        out["r_sel"][t] = r_sel
        sw2 = float(np.sum(w_ns[sub] ** 2))
        out["n_eff"][t] = (sw_ns * sw_ns) / max(sw2, 1e-12)
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    s1 = json.loads(STAGE1_JSON.read_text())
    tile_names = s1["meta"]["tiles"]
    tile_paths = [str(TILE_DIR / name) for name in tile_names]

    n_pairs_per_tile = N_PAIRS_PER_TILE_BIN * len(SOURCE_BINS)
    n_pairs_total = N_TILES * n_pairs_per_tile
    n_obj = 2 * n_pairs_total

    log(f"Extracting {n_pairs_total:,} noise-replaced uberseg stamps across {N_TILES} tiles...", t0)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        tile_data = list(
            ex.map(
                extract_tile_stamps,
                [(tile_paths[it], n_pairs_per_tile, SEED + 100 + it) for it in range(N_TILES)],
            )
        )

    b9 = np.load(BURST9_NPZ, allow_pickle=True)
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
    pair_seeds = np.empty(n_obj, dtype=np.uint64)

    cursor = 0
    pair_idx = 0
    for it in range(N_TILES):
        st_tile, sig_t, sc_t, fwhm_t = tile_data[it]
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

            for pi in pick:
                hlr_g = float(np.clip(hlr_pool[pi], 0.12, 1.8))
                n_g = float(np.clip(n_pool[pi], 0.5, 4.0))
                e_mag = float(np.clip(e_pool[pi], 0.0, 0.70))
                theta_e = float(rng.uniform(0.0, math.pi))
                e1_g = e_mag * math.cos(2.0 * theta_e)
                e2_g = e_mag * math.sin(2.0 * theta_e)
                snr_g = float(np.clip(snr_pool[pi], 8.0, 250.0))
                r_eff_px = math.hypot(hlr_g, 0.5 * fwhm_t) / sc_t
                flx_g = snr_g * sig_t * math.sqrt(max(4.0 * math.pi * (r_eff_px ** 2), 4.0))
                dx0 = float(rng.uniform(-0.5, 0.5))
                dy0 = float(rng.uniform(-0.5, 0.5))
                ep1 = float(rng.normal(0.0, 0.025))
                ep2 = float(rng.normal(0.0, 0.025))
                pseed = 100_000 + pair_idx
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
                    pair_seeds[cursor] = pseed  # IDENTICAL fixnoise seed for 90-deg CRN pair!
                    cursor += 1
                st_idx += 1
                pair_idx += 1

    log(f"Running paired-seed Metacal ({n_obj:,} galaxies x 5 levels) on {N_WORKERS} workers...", t0)
    chunk = max(1, (n_obj + N_WORKERS - 1) // N_WORKERS)
    tasks = []
    for s0 in range(0, n_obj, chunk):
        s1_idx = min(n_obj, s0 + chunk)
        tasks.append(
            (
                s0,
                flux[s0:s1_idx],
                hlr[s0:s1_idx],
                n_sersic[s0:s1_idx],
                e1[s0:s1_idx],
                e2[s0:s1_idx],
                dx_sub[s0:s1_idx],
                dy_sub[s0:s1_idx],
                t_psf[s0:s1_idx],
                e1_psf[s0:s1_idx],
                e2_psf[s0:s1_idx],
                sky_stamps[s0:s1_idx],
                sigma_sky[s0:s1_idx],
                px_scale[s0:s1_idx],
                pair_seeds[s0:s1_idx],
            )
        )

    merged: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for s0, part in ex.map(_render_and_metacal_chunk, tasks):
            n_c = part["ok_noshear"].shape[1]
            if not merged:
                for k, v in part.items():
                    merged[k] = np.empty((len(PEDESTAL_LEVELS), n_obj), dtype=v.dtype)
            for k, v in part.items():
                merged[k][:, s0 : s0 + n_c] = v
    log("Finished paired-seed Metacal across all 5 pedestal levels!", t0)

    subsets = {"all": np.ones(n_obj, dtype=bool)}
    for ib, sbin in enumerate(SOURCE_BINS):
        subsets[sbin] = bin_ids == ib

    specs = (
        ("mcal_0.707", 10.0, 0.707, False),
        ("mcal_0.707_smooth", 12.5, 0.707, True),
        ("mcal_0.5", 10.0, 0.50, False),
    )
    results_1b: dict[str, dict[str, dict[str, object]]] = {}
    for ename, snr_min, t_min, smooth in specs:
        results_1b[ename] = {}
        for sname, smask in subsets.items():
            m_mat = np.empty((N_TILES, len(PEDESTAL_LEVELS)), dtype=np.float64)
            rt_mat = np.empty_like(m_mat)
            rg_mat = np.empty_like(m_mat)
            rs_mat = np.empty_like(m_mat)
            ne_mat = np.empty_like(m_mat)
            for il in range(len(PEDESTAL_LEVELS)):
                r = eval_mc_level_jk(merged, il, tile_ids, smask, snr_min=snr_min, t_min=t_min, smooth=smooth)
                m_mat[:, il] = r["m"]
                rt_mat[:, il] = r["r_tot"]
                rg_mat[:, il] = r["r_gamma"]
                rs_mat[:, il] = r["r_sel"]
                ne_mat[:, il] = r["n_eff"]
            summ = summarize_paired_pedestal_slope(m_mat, rt_mat, rg_mat, rs_mat, ne_mat, PEDESTAL_LEVELS)
            results_1b[ename][sname] = {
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
        sa = results_1b[ename]["all"]
        log(
            f"  [Stage 1b {ename:17s}] dm/db = {sa['dm_db_slope']:+.4f} +/- {sa['dm_db_slope_err']:.4f} /sig | "
            f"dln(n)/db = {sa['dln_neff_db']:+.2f} | dln(R)/db = {sa['dln_rtot_db']:+.2f} | "
            f"d2m/db2 = {sa['d2m_db2_curv']:+.2f} +/- {sa['d2m_db2_curv_err']:.2f}",
            t0,
        )

    OUT_1B_JSON.write_text(json.dumps({"meta": {"n_pairs_total": n_pairs_total, "g_step_ext": G_STEP_EXT, "mcal_step": MCAL_STEP, "walltime_s": round(time.time() - t0, 1)}, "metacal_precision": results_1b}, indent=2))

    # Merge precision Metacal Part A into Stage 1 JSON cleanly
    for ename in ("mcal_0.707", "mcal_0.707_smooth", "mcal_0.5"):
        s1["part_a_pedestal_slopes"][ename] = results_1b[ename]
    s1["meta"]["stage1b_metacal_n_pairs"] = n_pairs_total
    s1["meta"]["stage1b_mcal_step"] = MCAL_STEP
    s1["meta"]["stage1b_g_step_ext"] = G_STEP_EXT
    STAGE1_JSON.write_text(json.dumps(s1, indent=2))
    log(f"Merged precision Metacal slopes into {STAGE1_JSON}", t0)


if __name__ == "__main__":
    main()
