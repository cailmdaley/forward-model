#!/usr/bin/env python3
"""River 1 Wave 2 Pillar 2: Size-Split Metacal Selection-Response & Blending Calibration
in realistic UNIONS r-band image simulations (narcissus.galaxies.population + ngmix + genshear).

HARD BLINDING WALL: Strictly mock-based image simulations! Zero real galaxy data.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import galsim
import jax
import ngmix
import ngmix.metacal
import numpy as np
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection

import narcissus.galaxies.population as pop
from narcissus.measure import (
    calibrate_paired_size_split,
    compute_metacal_response,
    decompose_size_split_selection_response,
)

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w2_sizesplit_metacal.json")

PIXEL_SCALE = 0.187  # MegaCam r-band [arcsec/px]
STAMP_SIZE = 65      # 65x65 for genshear; central 51x51 for ngmix metacal
PSF_SIZE = 51
G_TRUE = 0.02        # paired +0.02 / -0.02
DG_MCAL = 0.01       # ngmix metacal step
N_PAIRS = 4000       # 8,000 galaxies per shear arm (90-deg rotated pairs)
PSF_FWHM = 0.65      # arcsec
PSF_BETA = 3.5       # Moffat beta
PSF_E1 = 0.015
PSF_E2 = -0.010
# UNIONS r-band coadd 5-sigma depth ~ 24.5 in 1.5" aperture (f_24.5 = 0.1585 nmgy).
# Calibrated so ~75% of r<24.3 galaxies pass S/N > 10 & T/T_PSF > 0.707 (~5,500-6,000 selected):
SIGMA_PIX_NMGY = 0.0024
NBR_DENSITY_ARCMIN2 = 65.0  # UNIONS r < 26.5 neighbour density
NBR_RADIUS_ARCSEC = 5.0
SEED = 20261214


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def angular_diameter_distance_mpc_h(z: np.ndarray, omega_m: float = 0.315) -> np.ndarray:
    """Flat LambdaCDM D_A(z) in Mpc/h (c/H0 = 2997.92458 Mpc/h)."""
    z_a = np.asarray(z, dtype=np.float64)
    z_grid = np.linspace(0.0, max(float(np.max(z_a)), 2.0), 2000)
    ez = np.sqrt(omega_m * (1.0 + z_grid) ** 3 + (1.0 - omega_m))
    chi = np.zeros_like(z_grid)
    dz = z_grid[1] - z_grid[0]
    chi[1:] = 2997.92458 * np.cumsum(0.5 * (1.0 / ez[:-1] + 1.0 / ez[1:]) * dz)
    chi_z = np.interp(z_a, z_grid, chi)
    return chi_z / (1.0 + z_a)


def sample_unions_population(n_pairs: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Sample realistic UNIONS DR6 r-band target galaxies and r<26.5 neighbour pool from narcissus.galaxies.population."""
    params = pop.default_params()
    tables = pop.sed_tables(("cfht_megacam-r",))
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)

    # Target galaxies: r < 24.4 (area=0.15 deg^2 gives ~15k galaxies)
    p_targ = pop.sample_population(params, tables, area=0.15, key=k1, mag_limit=24.4, band="cfht_megacam-r")
    is_gal = (p_targ.object_type == 0) & np.isfinite(p_targ.flux[:, 0]) & (p_targ.flux[:, 0] > 0)
    mag_r = 22.5 - 2.5 * np.log10(np.maximum(p_targ.flux[:, 0], 1e-12))
    sel = is_gal & (mag_r >= 20.0) & (mag_r <= 24.3) & (p_targ.hlr >= 0.08) & (p_targ.hlr <= 1.2)
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(seed + 1)
    pick = rng.choice(idx, size=n_pairs, replace=len(idx) < n_pairs)

    # Clip intrinsic |e| <= 0.70 and Sersic n in [0.6, 4.0] for GalSim stability
    e1_0 = np.asarray(p_targ.e1[pick], dtype=np.float64)
    e2_0 = np.asarray(p_targ.e2[pick], dtype=np.float64)
    emag = np.hypot(e1_0, e2_0)
    scale_e = np.where(emag > 0.70, 0.70 / np.maximum(emag, 1e-12), 1.0)
    e1_0 *= scale_e
    e2_0 *= scale_e

    # 90-degree rotated shape-noise-cancelled pairs
    targets = {
        "flux": np.concatenate([p_targ.flux[pick, 0], p_targ.flux[pick, 0]]).astype(np.float64),
        "hlr": np.concatenate([p_targ.hlr[pick], p_targ.hlr[pick]]).astype(np.float64),
        "sersic_n": np.clip(np.concatenate([p_targ.sersic_n[pick], p_targ.sersic_n[pick]]), 0.6, 3.5).astype(np.float64),
        "e1": np.concatenate([e1_0, -e1_0]),
        "e2": np.concatenate([e2_0, -e2_0]),
        "z": np.concatenate([p_targ.z[pick], p_targ.z[pick]]).astype(np.float64),
        "pop": np.concatenate([p_targ.population[pick], p_targ.population[pick]]).astype(np.int32),
        "pair_id": np.concatenate([np.arange(n_pairs), np.arange(n_pairs)]).astype(np.int64),
        "dx_sub": rng.uniform(-0.5, 0.5, size=2 * n_pairs),
        "dy_sub": rng.uniform(-0.5, 0.5, size=2 * n_pairs),
    }

    # Neighbour pool: r < 26.5
    p_nbr = pop.sample_population(params, tables, area=0.05, key=k2, mag_limit=26.5, band="cfht_megacam-r")
    is_ng = (p_nbr.object_type == 0) & np.isfinite(p_nbr.flux[:, 0]) & (p_nbr.flux[:, 0] > 0)
    nmag = 22.5 - 2.5 * np.log10(np.maximum(p_nbr.flux[:, 0], 1e-12))
    nsel = is_ng & (nmag >= 21.0) & (nmag <= 26.5) & (p_nbr.hlr >= 0.05) & (p_nbr.hlr <= 1.2)
    nidx = np.flatnonzero(nsel)
    ne1 = np.asarray(p_nbr.e1[nidx], dtype=np.float64)
    ne2 = np.asarray(p_nbr.e2[nidx], dtype=np.float64)
    nem = np.hypot(ne1, ne2)
    nsc = np.where(nem > 0.70, 0.70 / np.maximum(nem, 1e-12), 1.0)
    nbr_pool = {
        "flux": np.asarray(p_nbr.flux[nidx, 0], dtype=np.float64),
        "hlr": np.asarray(p_nbr.hlr[nidx], dtype=np.float64),
        "sersic_n": np.clip(np.asarray(p_nbr.sersic_n[nidx], dtype=np.float64), 0.6, 3.0),
        "e1": ne1 * nsc,
        "e2": ne2 * nsc,
    }
    return targets, nbr_pool


def build_psf_stamp() -> tuple[galsim.GSObject, np.ndarray]:
    psf = galsim.Moffat(beta=PSF_BETA, fwhm=PSF_FWHM).shear(g1=PSF_E1, g2=PSF_E2)
    pim = psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
    pim /= float(pim.sum())
    return psf, pim


def _sim_and_metacal_chunk(args: tuple) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
    """Render stamps and run 5-branch ngmix metacal for a chunk of galaxies."""
    start_idx, t_chunk, nbr_pool, arm_mode, g_app, seed = args
    n_c = len(t_chunk["flux"])

    psf_obj, psf_arr = build_psf_stamp()
    p_cen = (PSF_SIZE - 1) / 2.0
    p_jac = ngmix.DiagonalJacobian(row=p_cen, col=p_cen, scale=PIXEL_SCALE)
    psf_obs = ngmix.Observation(image=psf_arr, jacobian=p_jac)

    stamps = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    c0 = (STAMP_SIZE - 51) // 2
    c1 = c0 + 51
    wgt = np.full((51, 51), 1.0 / (SIGMA_PIX_NMGY ** 2), dtype=np.float64)

    cols = {
        "flags": np.ones(n_c, dtype=np.int32),
        "e1_ns": np.full(n_c, np.nan), "e2_ns": np.full(n_c, np.nan),
        "e1_1p": np.full(n_c, np.nan), "e1_1m": np.full(n_c, np.nan),
        "e2_2p": np.full(n_c, np.nan), "e2_2m": np.full(n_c, np.nan),
        "T_ns": np.full(n_c, np.nan), "T_1p": np.full(n_c, np.nan),
        "T_1m": np.full(n_c, np.nan), "T_2p": np.full(n_c, np.nan), "T_2m": np.full(n_c, np.nan),
        "Tr_ns": np.full(n_c, np.nan), "Tr_1p": np.full(n_c, np.nan),
        "Tr_1m": np.full(n_c, np.nan), "Tr_2p": np.full(n_c, np.nan), "Tr_2m": np.full(n_c, np.nan),
        "snr_ns": np.full(n_c, np.nan), "snr_1p": np.full(n_c, np.nan),
        "snr_1m": np.full(n_c, np.nan), "snr_2p": np.full(n_c, np.nan), "snr_2m": np.full(n_c, np.nan),
        "n_nbr": np.zeros(n_c, dtype=np.int16),
    }

    mean_nbr = NBR_DENSITY_ARCMIN2 * np.pi * (NBR_RADIUS_ARCSEC / 60.0) ** 2
    n_pool = len(nbr_pool["flux"])

    for i in range(n_c):
        # Target galaxy
        gal = galsim.Sersic(
            n=float(t_chunk["sersic_n"][i]),
            half_light_radius=float(t_chunk["hlr"][i]),
            flux=float(t_chunk["flux"][i]),
            trunc=4.5 * float(t_chunk["hlr"][i]),
        )
        gal = gal.shear(g1=float(t_chunk["e1"][i]), g2=float(t_chunk["e2"][i]))
        gal = gal.shear(g1=float(g_app), g2=0.0)
        gal = gal.shift(float(t_chunk["dx_sub"][i]) * PIXEL_SCALE, float(t_chunk["dy_sub"][i]) * PIXEL_SCALE)
        scene = galsim.Convolve(gal, psf_obj)

        # Deterministic neighbour draw keyed by pair_id so +g and -g arms share exact neighbour layout!
        if arm_mode != "isolated":
            nr_seed = int(t_chunk["pair_id"][i]) * 10007 + 31337
            rng_nbr = np.random.default_rng(nr_seed)
            n_n = int(rng_nbr.poisson(mean_nbr))
            cols["n_nbr"][i] = n_n
            if n_n > 0:
                comps = [scene]
                for _ in range(n_n):
                    j = int(rng_nbr.integers(0, n_pool))
                    # Place neighbour in annulus [0.6", NBR_RADIUS_ARCSEC]
                    r_arc = float(np.sqrt(rng_nbr.uniform(0.6**2, NBR_RADIUS_ARCSEC**2)))
                    ang = float(rng_nbr.uniform(0.0, 2.0 * np.pi))
                    ngal = galsim.Sersic(
                        n=float(nbr_pool["sersic_n"][j]),
                        half_light_radius=float(nbr_pool["hlr"][j]),
                        flux=float(nbr_pool["flux"][j]),
                        trunc=4.5 * float(nbr_pool["hlr"][j]),
                    ).shear(g1=float(nbr_pool["e1"][j]), g2=float(nbr_pool["e2"][j]))
                    if arm_mode == "blended_cosheared":
                        ngal = ngal.shear(g1=float(g_app), g2=0.0)
                    ngal = ngal.shift(r_arc * np.cos(ang), r_arc * np.sin(ang))
                    comps.append(galsim.Convolve(ngal, psf_obj))
                scene = galsim.Add(comps)

        im = scene.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
        # Common random numbers across +g / -g arms AND 90-deg rotated noise for pair cancellation!
        pid = int(t_chunk["pair_id"][i])
        is_rot90 = (start_idx + i) >= N_PAIRS
        rng_noise = np.random.default_rng(pid * 7919 + 4242)
        noise_im = rng_noise.normal(0.0, SIGMA_PIX_NMGY, size=im.shape)
        if is_rot90:
            noise_im = np.rot90(noise_im)
        im += noise_im
        stamps[i] = im.astype(np.float32)

        # ngmix 5-branch metacal on central 51x51 with EXACT CRN seed across +g / -g arms
        nrng = np.random.RandomState((int(start_idx + i) * 1009 + 77) % (2**31 - 1))
        g_prior = ngmix.priors.GPriorBA(sigma=0.25, rng=nrng)
        t_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=nrng)
        f_prior = ngmix.priors.FlatPrior(-1e4, 1e9, rng=nrng)
        c_prior = ngmix.priors.CenPrior(0.0, 0.0, 0.5, 0.5, rng=nrng)
        prior = ngmix.joint_prior.PriorSimpleSep(c_prior, g_prior, t_prior, f_prior)
        psf_runner = ngmix.runners.PSFRunner(
            fitter=ngmix.fitting.Fitter(model="gauss"),
            guesser=ngmix.guessers.SimplePSFGuesser(rng=nrng),
        )
        runner = ngmix.runners.Runner(
            fitter=ngmix.fitting.Fitter(model="gauss", prior=prior),
            guesser=ngmix.guessers.TPSFFluxAndPriorGuesser(rng=nrng, T=0.2, prior=prior),
        )
        boot = ngmix.metacal.MetacalBootstrapper(
            runner=runner,
            psf_runner=psf_runner,
            rng=nrng,
            psf="gauss",
            types=["noshear", "1p", "1m", "2p", "2m"],
            step=DG_MCAL,
            fixnoise=True,
        )

        cut = im[c0:c1, c0:c1]
        cen = 25.0
        jac = ngmix.DiagonalJacobian(
            row=cen + float(t_chunk["dy_sub"][i]),
            col=cen + float(t_chunk["dx_sub"][i]),
            scale=PIXEL_SCALE,
        )
        obs = ngmix.Observation(image=cut, weight=wgt, jacobian=jac, psf=psf_obs)
        try:
            res, obs_dict = boot.go(obs)
            if all(res[k]["flags"] == 0 for k in ("noshear", "1p", "1m", "2p", "2m")):
                tpsf = {k: float(obs_dict[k].psf.meta["result"]["T"]) for k in ("noshear", "1p", "1m", "2p", "2m")}
                if all(v > 0.0 for v in tpsf.values()):
                    cols["flags"][i] = 0
                    cols["e1_ns"][i] = float(res["noshear"]["g"][0])
                    cols["e2_ns"][i] = float(res["noshear"]["g"][1])
                    cols["e1_1p"][i] = float(res["1p"]["g"][0])
                    cols["e1_1m"][i] = float(res["1m"]["g"][0])
                    cols["e2_2p"][i] = float(res["2p"]["g"][1])
                    cols["e2_2m"][i] = float(res["2m"]["g"][1])
                    for short, longk in [("ns", "noshear"), ("1p", "1p"), ("1m", "1m"), ("2p", "2p"), ("2m", "2m")]:
                        T_val = float(res[longk]["T"])
                        cols[f"T_{short}"][i] = T_val
                        cols[f"Tr_{short}"][i] = T_val / tpsf[longk]
                        cols[f"snr_{short}"][i] = float(res[longk]["s2n"])
        except Exception:
            continue

    return start_idx, stamps, cols


def run_arm_metacal_and_genshear(
    targets: dict[str, np.ndarray],
    nbr_pool: dict[str, np.ndarray],
    arm_mode: str,
    g_app: float,
    t_split_gs: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Run rendering + 5-branch ngmix metacal + genshear Moments on one shear arm."""
    n_obj = len(targets["flux"])
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")), 16)
    chunk_size = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for w_idx, s0 in enumerate(range(0, n_obj, chunk_size)):
        s1 = min(s0 + chunk_size, n_obj)
        t_chunk = {k: v[s0:s1] for k, v in targets.items()}
        tasks.append((s0, t_chunk, nbr_pool, arm_mode, g_app, seed + w_idx * 997))

    ctx = multiprocessing.get_context("spawn")
    stamps_all = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    mcal_all: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, st_c, cols_c in ex.map(_sim_and_metacal_chunk, tasks):
            s1 = s0 + len(st_c)
            stamps_all[s0:s1] = st_c
            if not mcal_all:
                for k, v in cols_c.items():
                    mcal_all[k] = np.empty(n_obj, dtype=v.dtype)
            for k, v in cols_c.items():
                mcal_all[k][s0:s1] = v

    # Run genshear Moments on the exact same stamps (all, small-half, large-half)
    _, psf_arr = build_psf_stamp()
    psfs = np.broadcast_to(psf_arr.astype(np.float32)[None, :, :], (n_obj, PSF_SIZE, PSF_SIZE)).copy()
    mks = np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    jacs = np.broadcast_to(
        np.array([[PIXEL_SCALE, 0.0], [0.0, PIXEL_SCALE]], dtype=np.float64)[None, :, :], (n_obj, 2, 2)
    ).copy()
    sigs = np.full(n_obj, SIGMA_PIX_NMGY, dtype=np.float64)
    half = (STAMP_SIZE - 1) / 2.0
    cens = np.column_stack([half + targets["dy_sub"], half + targets["dx_sub"]])
    batch = StampBatch(
        images=stamps_all,
        masks=mks,
        psfs=psfs,
        jacobians=jacs,
        centres=cens,
        sigma=sigs,
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=np.uint64(50000) + np.arange(n_obj, dtype=np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )

    gs_cfgs = {
        "all": GsConfig(estimator="moments", selection=GsSelection(snr=(10.0, 500.0), size=(0.707, 9.0), delta=0.075), batch_size=256, epoch_budget=512),
        "small": GsConfig(estimator="moments", selection=GsSelection(snr=(10.0, 500.0), size=(0.707, t_split_gs), delta=0.075), batch_size=256, epoch_budget=512),
        "large": GsConfig(estimator="moments", selection=GsSelection(snr=(10.0, 500.0), size=(t_split_gs, 9.0), delta=0.075), batch_size=256, epoch_budget=512),
    }
    gs_out = {}
    for kname, gcfg in gs_cfgs.items():
        est = gs_measure(batch, gcfg)
        gs_out[kname] = {
            "e1": np.asarray(est.e[:, 0], dtype=np.float64),
            "w": np.asarray(est.w, dtype=np.float64),
            "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
            "R11": np.asarray(est.R[:, 0, 0], dtype=np.float64),
            "flags": np.asarray(est.flags, dtype=np.int32),
        }

    return mcal_all, gs_out


def calibrate_genshear_paired(gs_pos: dict, gs_neg: dict, pair_id: np.ndarray, g_true: float) -> dict:
    """Calibrate genshear Stein-differentiable per-half estimator with 20-patch pair jackknife."""
    def _m_half(gp, gn, mask):
        ok_p = (gp["flags"] == 0) & np.isfinite(gp["e1"]) & np.isfinite(gp["Rw11"]) & mask
        ok_n = (gn["flags"] == 0) & np.isfinite(gn["e1"]) & np.isfinite(gn["Rw11"]) & mask
        # genshear returns w*e1 or e1 with weight w: shear estimator is sum(w * e1) / sum(Rw11)
        num_p = np.sum(gp["w"][ok_p] * gp["e1"][ok_p])
        den_p = np.sum(gp["Rw11"][ok_p])
        num_n = np.sum(gn["w"][ok_n] * gn["e1"][ok_n])
        den_n = np.sum(gn["Rw11"][ok_n])
        g_est = 0.5 * (num_p / den_p - num_n / den_n)
        return float(g_est / g_true - 1.0), float(0.5 * (den_p / max(np.sum(gp["w"][ok_p]), 1e-12) + den_n / max(np.sum(gn["w"][ok_n]), 1e-12)))

    n_obj = len(pair_id)
    all_m = np.ones(n_obj, dtype=bool)
    m_sm, r_sm = _m_half(gs_pos["small"], gs_neg["small"], all_m)
    m_lg, r_lg = _m_half(gs_pos["large"], gs_neg["large"], all_m)
    m_all, r_all = _m_half(gs_pos["all"], gs_neg["all"], all_m)

    uniq = np.unique(pair_id)
    bins = np.array_split(uniq, 20)
    jk_sm, jk_lg, jk_dm = [], [], []
    for grp in bins:
        keep = ~np.isin(pair_id, grp)
        s_i, _ = _m_half(gs_pos["small"], gs_neg["small"], keep)
        l_i, _ = _m_half(gs_pos["large"], gs_neg["large"], keep)
        jk_sm.append(s_i)
        jk_lg.append(l_i)
        jk_dm.append(l_i - s_i)
    fac = 19.0 / 20.0
    return {
        "m_all": m_all,
        "m_small": m_sm,
        "m_small_err": float(np.sqrt(fac * np.sum((np.asarray(jk_sm) - np.mean(jk_sm)) ** 2))),
        "m_large": m_lg,
        "m_large_err": float(np.sqrt(fac * np.sum((np.asarray(jk_lg) - np.mean(jk_lg)) ** 2))),
        "delta_m": float(m_lg - m_sm),
        "delta_m_err": float(np.sqrt(fac * np.sum((np.asarray(jk_dm) - np.mean(jk_dm)) ** 2))),
        "R_eff_small": r_sm,
        "R_eff_large": r_lg,
    }


def evaluate_metacal_splits(
    m_pos: dict[str, np.ndarray],
    m_neg: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    t_split: float,
    re_split_kpc_h: float,
) -> dict:
    """Evaluate both 50/50 T/T_PSF split and 50/50 physical R_e(z) split."""
    da_mpc_h = angular_diameter_distance_mpc_h(targets["z"])
    # Convert T [arcsec^2] -> physical R_e [kpc/h]: R_e_arcsec = 1.1774 * sqrt(max(T, 0) / 2)
    # R_e_kpc_h = R_e_arcsec * (pi / (180*3600)) * D_A[Mpc/h] * 1000
    arcsec_to_kpc = (np.pi / (180.0 * 3600.0)) * da_mpc_h * 1000.0

    def _build_pack(m: dict[str, np.ndarray], split_kind: str) -> dict[str, np.ndarray]:
        ok = m["flags"] == 0
        pack = {
            "e1_ns": m["e1_ns"], "e2_ns": m["e2_ns"],
            "e1_1p": m["e1_1p"], "e1_1m": m["e1_1m"],
            "e2_2p": m["e2_2p"], "e2_2m": m["e2_2m"],
            "pair_id": targets["pair_id"],
        }
        for sh in ("ns", "1p", "1m", "2p", "2m"):
            outer = ok & (m[f"snr_{sh}"] > 10.0) & (m[f"Tr_{sh}"] > 0.707) & (m[f"Tr_{sh}"] < 9.0)
            pack[f"outer_{sh}"] = outer
            if split_kind == "median_Tratio":
                pack[f"small_{sh}"] = m[f"Tr_{sh}"] <= t_split
            else:
                re_kpc_h = 1.1774 * np.sqrt(np.maximum(m[f"T_{sh}"], 0.0) / 2.0) * arcsec_to_kpc
                pack[f"small_{sh}"] = re_kpc_h <= re_split_kpc_h
        return pack

    out = {}
    for split_kind in ("median_Tratio", "Re_phys_split"):
        p_pos = _build_pack(m_pos, split_kind)
        p_neg = _build_pack(m_neg, split_kind)

        # Response decomposition on +g and -g averaged
        dec_sm_p = decompose_size_split_selection_response(
            p_pos["e1_ns"], p_pos["outer_ns"], p_pos["outer_1p"], p_pos["outer_1m"],
            p_pos["small_ns"], p_pos["small_1p"], p_pos["small_1m"], dg=DG_MCAL,
        )
        dec_sm_n = decompose_size_split_selection_response(
            p_neg["e1_ns"], p_neg["outer_ns"], p_neg["outer_1p"], p_neg["outer_1m"],
            p_neg["small_ns"], p_neg["small_1p"], p_neg["small_1m"], dg=DG_MCAL,
        )
        dec_lg_p = decompose_size_split_selection_response(
            p_pos["e1_ns"], p_pos["outer_ns"], p_pos["outer_1p"], p_pos["outer_1m"],
            ~p_pos["small_ns"], ~p_pos["small_1p"], ~p_pos["small_1m"], dg=DG_MCAL,
        )
        dec_lg_n = decompose_size_split_selection_response(
            p_neg["e1_ns"], p_neg["outer_ns"], p_neg["outer_1p"], p_neg["outer_1m"],
            ~p_neg["small_ns"], ~p_neg["small_1p"], ~p_neg["small_1m"], dg=DG_MCAL,
        )
        dec_sm = {k: 0.5 * (dec_sm_p[k] + dec_sm_n[k]) for k in dec_sm_p}
        dec_lg = {k: 0.5 * (dec_lg_p[k] + dec_lg_n[k]) for k in dec_lg_p}

        # Detailed responses
        r_sm_p = compute_metacal_response(
            p_pos["e1_ns"], p_pos["e2_ns"], p_pos["e1_1p"], p_pos["e1_1m"], p_pos["e2_2p"], p_pos["e2_2m"],
            p_pos["outer_ns"] & p_pos["small_ns"], p_pos["outer_1p"] & p_pos["small_1p"],
            p_pos["outer_1m"] & p_pos["small_1m"], p_pos["outer_2p"] & p_pos["small_2p"],
            p_pos["outer_2m"] & p_pos["small_2m"], dg=DG_MCAL,
        )
        r_lg_p = compute_metacal_response(
            p_pos["e1_ns"], p_pos["e2_ns"], p_pos["e1_1p"], p_pos["e1_1m"], p_pos["e2_2p"], p_pos["e2_2m"],
            p_pos["outer_ns"] & (~p_pos["small_ns"]), p_pos["outer_1p"] & (~p_pos["small_1p"]),
            p_pos["outer_1m"] & (~p_pos["small_1m"]), p_pos["outer_2p"] & (~p_pos["small_2p"]),
            p_pos["outer_2m"] & (~p_pos["small_2m"]), dg=DG_MCAL,
        )
        r_all_p = compute_metacal_response(
            p_pos["e1_ns"], p_pos["e2_ns"], p_pos["e1_1p"], p_pos["e1_1m"], p_pos["e2_2p"], p_pos["e2_2m"],
            p_pos["outer_ns"], p_pos["outer_1p"], p_pos["outer_1m"], p_pos["outer_2p"], p_pos["outer_2m"], dg=DG_MCAL,
        )

        modes = {}
        for mode in ("R_gamma_only", "global_Rs", "per_half_full"):
            r = calibrate_paired_size_split(p_pos, p_neg, g_true=G_TRUE, dg=DG_MCAL, response_mode=mode)
            modes[mode] = {
                "m_small": r.m_small, "m_small_err": r.m_small_err,
                "m_large": r.m_large, "m_large_err": r.m_large_err,
                "delta_m": r.delta_m, "delta_m_err": r.delta_m_err,
                "R_small": r.R_small, "R_large": r.R_large,
            }

        out[split_kind] = {
            "n_sel_all": r_all_p.n_sel,
            "n_sel_small": r_sm_p.n_sel,
            "n_sel_large": r_lg_p.n_sel,
            "R_gamma_small": r_sm_p.R_gamma_11,
            "R_gamma_large": r_lg_p.R_gamma_11,
            "R_S_global": r_all_p.R_S_11,
            "R_S_small_decomp": dec_sm,
            "R_S_large_decomp": dec_lg,
            "estimators": modes,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    log(f"Sampling {N_PAIRS} 90-deg pairs ({2*N_PAIRS} galaxies) from narcissus.galaxies.population (UNIONS DR6 r-band)...")
    targets, nbr_pool = sample_unions_population(N_PAIRS, SEED)
    log(f"Target pool: median r={22.5 - 2.5*np.log10(np.median(targets['flux'])):.2f}, median hlr={np.median(targets['hlr']):.3f}\", blue frac={np.mean(targets['pop']==0):.3f}")

    # First run isolated +g/-g to lock the exact median T/T_PSF and physical R_e split values
    arms_out = {}
    t_split = None
    re_split = None
    da_mpc_h = angular_diameter_distance_mpc_h(targets["z"])
    arcsec_to_kpc = (np.pi / (180.0 * 3600.0)) * da_mpc_h * 1000.0

    for arm_idx, arm_mode in enumerate(("isolated", "blended_cosheared", "blended_unsheared_nbr")):
        log(f"=== Running arm: {arm_mode} ===")
        t_split_use = 1.75 if t_split is None else t_split
        m_pos, gs_pos = run_arm_metacal_and_genshear(targets, nbr_pool, arm_mode, +G_TRUE, t_split_use, SEED + 10000 * arm_idx)
        m_neg, gs_neg = run_arm_metacal_and_genshear(targets, nbr_pool, arm_mode, -G_TRUE, t_split_use, SEED + 10000 * arm_idx)

        if t_split is None:
            ok_iso = (m_pos["flags"] == 0) & (m_pos["snr_ns"] > 10.0) & (m_pos["Tr_ns"] > 0.707) & (m_pos["Tr_ns"] < 9.0)
            t_split = float(np.median(m_pos["Tr_ns"][ok_iso]))
            re_iso = 1.1774 * np.sqrt(np.maximum(m_pos["T_ns"][ok_iso], 0.0) / 2.0) * arcsec_to_kpc[ok_iso]
            re_split = float(np.median(re_iso))
            log(f"Locked splits from isolated arm: T_split={t_split:.4f}, R_e_split={re_split:.3f} kpc/h (n_sel={int(ok_iso.sum())})")

        mcal_res = evaluate_metacal_splits(m_pos, m_neg, targets, t_split, re_split)
        gs_res = calibrate_genshear_paired(gs_pos, gs_neg, targets["pair_id"], G_TRUE)
        arms_out[arm_mode] = {
            "t_split": t_split,
            "re_split_kpc_h": re_split,
            "mean_n_nbr_within_5arcsec": float(np.mean(m_pos["n_nbr"])),
            "metacal": mcal_res,
            "genshear_smooth_split": gs_res,
        }
        for sk in ("median_Tratio", "Re_phys_split"):
            es = mcal_res[sk]["estimators"]
            log(
                f"  [{arm_mode} | {sk}] "
                f"R_gamma_only: dm={es['R_gamma_only']['delta_m']:+.4f}±{es['R_gamma_only']['delta_m_err']:.4f} | "
                f"global_Rs: dm={es['global_Rs']['delta_m']:+.4f}±{es['global_Rs']['delta_m_err']:.4f} | "
                f"per_half_full: dm={es['per_half_full']['delta_m']:+.4f}±{es['per_half_full']['delta_m_err']:.4f} "
                f"(m_sm={es['per_half_full']['m_small']:+.4f}, m_lg={es['per_half_full']['m_large']:+.4f})"
            )
        log(
            f"  [{arm_mode} | genshear_smooth] "
            f"m_sm={gs_res['m_small']:+.4f}±{gs_res['m_small_err']:.4f}, "
            f"m_lg={gs_res['m_large']:+.4f}±{gs_res['m_large_err']:.4f}, "
            f"dm={gs_res['delta_m']:+.4f}±{gs_res['delta_m_err']:.4f}"
        )

    out = {
        "blinding_statement": "STRICTLY MOCK-BASED: narcissus.galaxies.population UNIONS DR6 r-band image simulations only. Zero real galaxy data.",
        "config": {
            "n_pairs": N_PAIRS,
            "n_galaxies_per_shear_arm": 2 * N_PAIRS,
            "g_true": G_TRUE,
            "dg_metacal": DG_MCAL,
            "psf_fwhm_arcsec": PSF_FWHM,
            "psf_beta": PSF_BETA,
            "pixel_scale_arcsec": PIXEL_SCALE,
            "sigma_pix_nmgy": SIGMA_PIX_NMGY,
            "nbr_density_arcmin2": NBR_DENSITY_ARCMIN2,
            "t_split_median_Tratio": t_split,
        },
        "arms": arms_out,
        "total_elapsed_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved Pillar 2 size-split metacal/genshear results to {OUT_JSON} ({out['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
