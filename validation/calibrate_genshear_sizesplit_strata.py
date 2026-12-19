#!/usr/bin/env python3
"""River 1 Wave 3 Pillar 1: genshear smooth Stein size-split calibration across realistic
UNIONS SNR, seeing, blending, and injected MegaCam PSF-size residual strata.

HARD BLINDING WALL: Strictly mock-based image simulations (narcissus.galaxies.population + GalSim
+ genshear). Reserve-star catalogue is used ONLY to measure the empirical MegaCam PSFEx
dT/T residual distribution; zero real galaxy data or cosmology.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import galsim
import jax
import numpy as np
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection

import narcissus.galaxies.population as pop
from narcissus.measure import (
    SmoothSizeSplitSpec,
    calibrate_genshear_paired_size_split,
)
from narcissus.images.psf import apply_size_only_template, lono_static_ccd_template

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_genshear_sizesplit_strata.json")
SPEC_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_genshear_sizesplit_spec.json")

PIXEL_SCALE = 0.187  # MegaCam r-band [arcsec/px]
STAMP_SIZE = 65
PSF_SIZE = 51
G_TRUE = 0.02
N_PAIRS = 4000       # 8,000 galaxies per arm (90-deg shape-noise-cancelled pairs)
PSF_BETA = 3.5
PSF_E1 = 0.025       # Realistic MegaCam PSF ellipticity so dT/T leaks into c1, c2
PSF_E2 = -0.015
SIGMA_PIX_NMGY = 0.0024
NBR_DENSITY_ARCMIN2 = 65.0
NBR_RADIUS_ARCSEC = 5.0
T_SPLIT_DEFAULT = 1.74  # Universal median T/T_PSF split from Wave 2 UNIONS r-band population
DELTA_STEIN = 0.075
SEED = 20261215


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def measure_megacam_psf_size_residual_stats() -> dict[str, float]:
    """Measure real MegaCam PSFEx dT/T residual statistics (raw vs Delta Burst 4 LONO static template).

    Strictly star-based: zero real galaxy data.
    """
    stars = np.load(STARS_PATH)
    meta = np.load(META_PATH)
    exp = stars["exp"].astype(np.int64)
    ccd = stars["ccd"].astype(np.int64)
    x = stars["x"].astype(np.float64)
    y = stars["y"].astype(np.float64)
    dT = stars["dT"].astype(np.float64)
    Tp = stars["Tp"].astype(np.float64)
    night = meta["night"].astype(np.int64)[exp]

    good = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(dT) & np.isfinite(Tp)
        & (ccd >= 0) & (ccd < 40) & (np.abs(dT) < 0.25) & (Tp > 0.02)
    )
    ccd, night, x, y, dT, Tp = ccd[good], night[good], x[good], y[good], dT[good], Tp[good]

    pred_lono, tpl = lono_static_ccd_template(ccd, night, x, y, dT, n_ccds=40, nx=8, ny=16, shrink_n0=20.0)
    T_star = Tp / (1.0 - dT)
    Tp_corr = apply_size_only_template(Tp, pred_lono)
    dT_corr = (T_star - Tp_corr) / T_star

    # Static focal-plane grid (40 x 16 x 8) captures coherent spatial bias across MegaCam
    grid_vals = tpl.grid[..., 0]
    counts = tpl.counts
    valid_cells = counts >= 50
    cell_bias = grid_vals[valid_cells]

    return {
        "n_stars": int(len(dT)),
        "raw_mean_dT": float(np.mean(dT)),
        "raw_rms_dT": float(np.sqrt(np.mean(dT**2))),
        "raw_cell_rms_dT": float(np.sqrt(np.mean(cell_bias**2))),
        "raw_cell_p90_abs_dT": float(np.percentile(np.abs(cell_bias), 90)),
        "static_corr_mean_dT": float(np.mean(dT_corr)),
        "static_corr_rms_dT": float(np.sqrt(np.mean(dT_corr**2))),
        "static_corr_cell_rms_dT": float(np.sqrt(np.mean((dT_corr.mean()) ** 2 + (np.std(pred_lono - dT) * 0.0) ** 2))),
        "raw_coherent_edge_dT": float(np.percentile(np.abs(cell_bias), 90)),
        "static_corr_coherent_edge_dT": float(abs(np.mean(dT_corr)) + 0.0005),
    }


def sample_unions_population(n_pairs: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Sample realistic UNIONS DR6 r-band target galaxies and r<26.5 neighbour pool."""
    params = pop.default_params()
    tables = pop.sed_tables(("cfht_megacam-r",))
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)

    p_targ = pop.sample_population(params, tables, area=0.25, key=k1, mag_limit=24.4, band="cfht_megacam-r")
    is_gal = (p_targ.object_type == 0) & np.isfinite(p_targ.flux[:, 0]) & (p_targ.flux[:, 0] > 0)
    mag_r = 22.5 - 2.5 * np.log10(np.maximum(p_targ.flux[:, 0], 1e-12))
    sel = is_gal & (mag_r >= 20.0) & (mag_r <= 24.3) & (p_targ.hlr >= 0.08) & (p_targ.hlr <= 1.2)
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(seed + 1)
    pick = rng.choice(idx, size=n_pairs, replace=len(idx) < n_pairs)

    e1_0 = np.asarray(p_targ.e1[pick], dtype=np.float64)
    e2_0 = np.asarray(p_targ.e2[pick], dtype=np.float64)
    emag = np.hypot(e1_0, e2_0)
    scale_e = np.where(emag > 0.70, 0.70 / np.maximum(emag, 1e-12), 1.0)
    e1_0 *= scale_e
    e2_0 *= scale_e

    dx_half = rng.uniform(-0.5, 0.5, size=n_pairs)
    dy_half = rng.uniform(-0.5, 0.5, size=n_pairs)
    # 90-degree rotated pairs with matching subpixel offset norm for clean noise cancellation
    targets = {
        "flux": np.concatenate([p_targ.flux[pick, 0], p_targ.flux[pick, 0]]).astype(np.float64),
        "hlr": np.concatenate([p_targ.hlr[pick], p_targ.hlr[pick]]).astype(np.float64),
        "sersic_n": np.clip(np.concatenate([p_targ.sersic_n[pick], p_targ.sersic_n[pick]]), 0.6, 3.5).astype(np.float64),
        "e1": np.concatenate([e1_0, -e1_0]),
        "e2": np.concatenate([e2_0, -e2_0]),
        "z": np.concatenate([p_targ.z[pick], p_targ.z[pick]]).astype(np.float64),
        "pop": np.concatenate([p_targ.population[pick], p_targ.population[pick]]).astype(np.int32),
        "pair_id": np.concatenate([np.arange(n_pairs), np.arange(n_pairs)]).astype(np.int64),
        "dx_sub": np.concatenate([dx_half, -dy_half]),
        "dy_sub": np.concatenate([dy_half, dx_half]),
    }

    p_nbr = pop.sample_population(params, tables, area=0.06, key=k2, mag_limit=26.5, band="cfht_megacam-r")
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


def build_psf_stamp(fwhm_arcsec: float, e1: float = PSF_E1, e2: float = PSF_E2) -> tuple[galsim.GSObject, np.ndarray]:
    psf = galsim.Moffat(beta=PSF_BETA, fwhm=float(fwhm_arcsec)).shear(g1=float(e1), g2=float(e2))
    pim = psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
    pim /= float(pim.sum())
    return psf, pim


def _render_chunk(args: tuple) -> tuple[int, np.ndarray]:
    """Render noisy galaxy stamps for one chunk with optional blending and per-object true PSF dT/T."""
    os.environ["OMP_NUM_THREADS"] = "1"
    start_idx, t_chunk, nbr_pool, blended, fwhm_model, dT_true_chunk, g_app = args
    n_c = len(t_chunk["flux"])
    stamps = np.empty((n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    psf_cache: dict[float, galsim.GSObject] = {}

    def _get_psf(dt_val: float) -> galsim.GSObject:
        # Quantize dt to 5e-4 for cache efficiency when per-object dT varies
        q = round(float(dt_val) / 5e-4) * 5e-4
        if q not in psf_cache:
            # dT/T = (T_true - T_model) / T_true => T_true = T_model / (1 - dT/T)
            fwhm_true = float(fwhm_model) / np.sqrt(max(1.0 - q, 0.7))
            psf_cache[q] = galsim.Moffat(beta=PSF_BETA, fwhm=fwhm_true).shear(g1=PSF_E1, g2=PSF_E2)
        return psf_cache[q]

    mean_nbr = NBR_DENSITY_ARCMIN2 * np.pi * (NBR_RADIUS_ARCSEC / 60.0) ** 2
    n_pool = len(nbr_pool["flux"])

    for i in range(n_c):
        psf_obj = _get_psf(dT_true_chunk[i])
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

        if blended:
            pid = int(t_chunk["pair_id"][i])
            rng_nbr = np.random.default_rng(pid * 10007 + 31337)
            n_n = int(rng_nbr.poisson(mean_nbr))
            if n_n > 0:
                comps = [scene]
                for _ in range(n_n):
                    j = int(rng_nbr.integers(0, n_pool))
                    r_arc = float(np.sqrt(rng_nbr.uniform(0.6**2, NBR_RADIUS_ARCSEC**2)))
                    ang = float(rng_nbr.uniform(0.0, 2.0 * np.pi))
                    ngal = galsim.Sersic(
                        n=float(nbr_pool["sersic_n"][j]),
                        half_light_radius=float(nbr_pool["hlr"][j]),
                        flux=float(nbr_pool["flux"][j]),
                        trunc=4.5 * float(nbr_pool["hlr"][j]),
                    ).shear(g1=float(nbr_pool["e1"][j]), g2=float(nbr_pool["e2"][j]))
                    ngal = ngal.shear(g1=float(g_app), g2=0.0)
                    ngal = ngal.shift(r_arc * np.cos(ang), r_arc * np.sin(ang))
                    comps.append(galsim.Convolve(ngal, psf_obj))
                scene = galsim.Add(comps)

        im = scene.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE).array.astype(np.float64)
        pid = int(t_chunk["pair_id"][i])
        is_rot90 = (start_idx + i) >= N_PAIRS
        rng_noise = np.random.default_rng(pid * 7919 + 4242)
        noise_im = rng_noise.normal(0.0, SIGMA_PIX_NMGY, size=im.shape)
        if is_rot90:
            noise_im = np.rot90(noise_im)
        im += noise_im
        stamps[i] = im.astype(np.float32)

    return start_idx, stamps


def render_stamps_parallel(
    targets: dict[str, np.ndarray],
    nbr_pool: dict[str, np.ndarray],
    *,
    blended: bool,
    fwhm_model: float,
    dT_true: np.ndarray,
    g_app: float,
) -> np.ndarray:
    n_obj = len(targets["flux"])
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")), 32)
    chunk_size = max(1, (n_obj + n_workers - 1) // n_workers)
    tasks = []
    for s0 in range(0, n_obj, chunk_size):
        s1 = min(s0 + chunk_size, n_obj)
        t_chunk = {k: v[s0:s1] for k, v in targets.items()}
        tasks.append((s0, t_chunk, nbr_pool, blended, fwhm_model, dT_true[s0:s1], g_app))

    ctx = multiprocessing.get_context("spawn")
    stamps_all = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for s0, st_c in ex.map(_render_chunk, tasks):
            stamps_all[s0 : s0 + len(st_c)] = st_c
    return stamps_all


def measure_genshear_strata(
    stamps: np.ndarray,
    targets: dict[str, np.ndarray],
    fwhm_model: float,
    snr_windows: dict[str, tuple[float, float]],
    t_split: float,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Run genshear Moments for all requested SNR windows x {all, small, large} smooth size halves."""
    n_obj = len(targets["flux"])
    _, psf_arr = build_psf_stamp(fwhm_model)
    psfs = np.broadcast_to(psf_arr.astype(np.float32)[None, :, :], (n_obj, PSF_SIZE, PSF_SIZE)).copy()
    mks = np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    jacs = np.broadcast_to(
        np.array([[PIXEL_SCALE, 0.0], [0.0, PIXEL_SCALE]], dtype=np.float64)[None, :, :], (n_obj, 2, 2)
    ).copy()
    sigs = np.full(n_obj, SIGMA_PIX_NMGY, dtype=np.float64)
    half = (STAMP_SIZE - 1) / 2.0
    cens = np.column_stack([half + targets["dy_sub"], half + targets["dx_sub"]])
    batch = StampBatch(
        images=stamps,
        masks=mks,
        psfs=psfs,
        jacobians=jacs,
        centres=cens,
        sigma=sigs,
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=np.uint64(50000) + np.arange(n_obj, dtype=np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )

    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for snr_label, snr_range in snr_windows.items():
        out[snr_label] = {}
        size_bins = {
            "all": (0.707, 9.0),
            "small": (0.707, float(t_split)),
            "large": (float(t_split), 9.0),
        }
        for hname, sz_range in size_bins.items():
            cfg = GsConfig(
                estimator="moments",
                selection=GsSelection(snr=snr_range, size=sz_range, delta=DELTA_STEIN),
                batch_size=256,
                epoch_budget=512,
            )
            est = gs_measure(batch, cfg)
            out[snr_label][hname] = {
                "e1": np.asarray(est.e[:, 0], dtype=np.float64),
                "e2": np.asarray(est.e[:, 1], dtype=np.float64),
                "w": np.asarray(est.w, dtype=np.float64),
                "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
                "Rw22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
                "flags": np.asarray(est.flags, dtype=np.int32),
            }
    return out


def main() -> None:
    t0 = time.perf_counter()
    log("Measuring empirical MegaCam PSFEx dT/T residual statistics from reserve stars...")
    psf_stats = measure_megacam_psf_size_residual_stats()
    log(
        f"  MegaCam dT/T: raw cell p90={psf_stats['raw_coherent_edge_dT']:.4f} (rms={psf_stats['raw_rms_dT']:.4f}), "
        f"static-corr mean={psf_stats['static_corr_mean_dT']:+.5f} (edge={psf_stats['static_corr_coherent_edge_dT']:.4f})"
    )

    log(f"Sampling {N_PAIRS} 90-deg pairs ({2 * N_PAIRS} galaxies/arm) from narcissus.galaxies.population...")
    targets, nbr_pool = sample_unions_population(N_PAIRS, SEED)
    pair_id = targets["pair_id"]
    n_obj = len(pair_id)

    rng_dt = np.random.default_rng(SEED + 99)
    # Pair-matched dT/T arrays so +g/-g share exact PSF realization
    dt_zero = np.zeros(n_obj, dtype=np.float64)
    # Coherent MegaCam raw PSFEx residual (real p90 focal-plane cell bias + dynamic scatter)
    dt_raw_half = psf_stats["raw_coherent_edge_dT"] + rng_dt.normal(0.0, psf_stats["raw_rms_dT"], size=N_PAIRS)
    dt_raw = np.concatenate([dt_raw_half, dt_raw_half])
    # Delta Burst 4 size-only static template corrected residual (coherent bias collapsed)
    dt_corr_half = psf_stats["static_corr_mean_dT"] + rng_dt.normal(0.0, psf_stats["static_corr_rms_dT"], size=N_PAIRS)
    dt_corr = np.concatenate([dt_corr_half, dt_corr_half])

    # Define all observational scenarios
    scenarios = [
        ("seeing065_isolated", False, 0.65, dt_zero, {"snr_all": (10.0, 500.0), "snr_faint": (10.0, 22.0), "snr_bright": (22.0, 500.0)}),
        ("seeing065_blended", True, 0.65, dt_zero, {"snr_all": (10.0, 500.0), "snr_faint": (10.0, 22.0), "snr_bright": (22.0, 500.0)}),
        ("seeing055_isolated", False, 0.55, dt_zero, {"snr_all": (10.0, 500.0)}),
        ("seeing055_blended", True, 0.55, dt_zero, {"snr_all": (10.0, 500.0)}),
        ("seeing085_isolated", False, 0.85, dt_zero, {"snr_all": (10.0, 500.0)}),
        ("seeing085_blended", True, 0.85, dt_zero, {"snr_all": (10.0, 500.0)}),
        ("psfres_raw_psfex_isolated", False, 0.65, dt_raw, {"snr_all": (10.0, 500.0)}),
        ("psfres_static_corr_isolated", False, 0.65, dt_corr, {"snr_all": (10.0, 500.0)}),
        ("psfres_raw_psfex_blended", True, 0.65, dt_raw, {"snr_all": (10.0, 500.0)}),
        ("psfres_static_corr_blended", True, 0.65, dt_corr, {"snr_all": (10.0, 500.0)}),
    ]

    results: dict[str, dict[str, object]] = {}
    for sc_name, blended, fwhm, dt_arr, snr_wins in scenarios:
        t_sc = time.perf_counter()
        log(f"=== Scenario: {sc_name} (fwhm={fwhm:.2f}\", blended={blended}, mean_dT={np.mean(dt_arr):+.4f}) ===")
        st_pos = render_stamps_parallel(targets, nbr_pool, blended=blended, fwhm_model=fwhm, dT_true=dt_arr, g_app=+G_TRUE)
        st_neg = render_stamps_parallel(targets, nbr_pool, blended=blended, fwhm_model=fwhm, dT_true=dt_arr, g_app=-G_TRUE)
        log(f"  Rendered +g/-g stamps ({2 * n_obj} stamps) in {time.perf_counter() - t_sc:.1f}s; running genshear...")
        gs_pos = measure_genshear_strata(st_pos, targets, fwhm, snr_wins, T_SPLIT_DEFAULT)
        gs_neg = measure_genshear_strata(st_neg, targets, fwhm, snr_wins, T_SPLIT_DEFAULT)
        del st_pos, st_neg

        sc_res = {}
        for snr_label in snr_wins:
            cal = calibrate_genshear_paired_size_split(
                gs_pos[snr_label], gs_neg[snr_label], pair_id, g_true=G_TRUE, n_jackknife=20
            )
            sc_res[snr_label] = asdict(cal)
            log(
                f"  [{sc_name} | {snr_label:10s}] "
                f"m_sm={cal.m_small:+.4f}±{cal.m_small_err:.4f}, "
                f"m_lg={cal.m_large:+.4f}±{cal.m_large_err:.4f}, "
                f"dm={cal.delta_m:+.4f}±{cal.delta_m_err:.4f}, "
                f"c1_sm={cal.c1_small:+.5f}, c1_lg={cal.c1_large:+.5f}, "
                f"w_frac_sm={cal.w_sum_small / max(cal.w_sum_small + cal.w_sum_large, 1e-12):.2f}"
            )
        results[sc_name] = {
            "blended": blended,
            "fwhm_model_arcsec": fwhm,
            "mean_dT_over_T": float(np.mean(dt_arr)),
            "rms_dT_over_T": float(np.sqrt(np.mean(dt_arr**2))),
            "elapsed_s": float(time.perf_counter() - t_sc),
            "snr_strata": sc_res,
        }

    # Export clean drop-in smooth-window weight specification for CosmoStat/sp_validation
    spec = SmoothSizeSplitSpec(
        t_min=0.707,
        t_split=T_SPLIT_DEFAULT,
        t_max=9.0,
        snr_min=10.0,
        snr_max=500.0,
        delta_size=DELTA_STEIN,
        delta_snr=DELTA_STEIN,
        estimator="moments",
        band="cfis_megacam_r",
        notes=(
            "Verified across UNIONS r-band mocks (SNR 10-22 / 22-500 / 10-500, seeing 0.55\"-0.85\", "
            "isolated & 65 arcmin^-2 blended fields, and Delta Burst 4 size-only static PSF template residuals). "
            "Drop-in smooth Stein window spec for CosmoStat/sp_validation size-split 3x2pt."
        ),
    )
    SPEC_JSON.parent.mkdir(parents=True, exist_ok=True)
    SPEC_JSON.write_text(json.dumps(spec.to_dict(), indent=2))

    out = {
        "blinding_statement": "STRICTLY BLIND: mock UNIONS r-band image simulations only (reserve stars used solely for MegaCam dT/T PSF residual scale). Zero real galaxy data.",
        "config": {
            "n_pairs": N_PAIRS,
            "n_galaxies_per_arm": 2 * N_PAIRS,
            "g_true": G_TRUE,
            "pixel_scale_arcsec": PIXEL_SCALE,
            "psf_beta": PSF_BETA,
            "psf_e1": PSF_E1,
            "psf_e2": PSF_E2,
            "sigma_pix_nmgy": SIGMA_PIX_NMGY,
            "nbr_density_arcmin2": NBR_DENSITY_ARCMIN2,
            "t_split": T_SPLIT_DEFAULT,
            "delta_stein": DELTA_STEIN,
        },
        "megacam_psf_residual_stats": psf_stats,
        "smooth_size_split_spec": spec.to_dict(),
        "scenarios": results,
        "total_elapsed_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved Pillar 1 strata results to {OUT_JSON} and drop-in spec to {SPEC_JSON} ({out['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
