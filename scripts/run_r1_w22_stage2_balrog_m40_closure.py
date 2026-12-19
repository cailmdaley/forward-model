#!/usr/bin/env python3
"""River 1 Wave 22 (Stage 2): 90-deg CRN Euclid DR1 Balrog Closure for Coadd
M_40 Moffat-Wing Mitigation (`single_moffat_coadd` vs `swarp_stacked_exact` vs
`swarp_stacked_realistic`) across `gs_0.4_smooth` and `mcal_0.707`.

Strictly Euclid DR1 Wide North galaxy morphology (`burst9_dr1_empirical_samples.npz`),
Wave 21 empirical UNIONS exposure stacks & controlled Delta IQ ladder, synthetic
Balrog injections only. ZERO real UNIONS galaxy shear, ZERO Euclid Q1.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import ngmix
import ngmix.metacal
import numpy as np

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "higher_order_mitigation.py"
_spec = importlib.util.spec_from_file_location("higher_order_mitigation", _mod_path)
assert _spec is not None and _spec.loader is not None
_hom = importlib.util.module_from_spec(_spec)
sys.modules["higher_order_mitigation"] = _hom
_spec.loader.exec_module(_hom)

PIXEL_SCALE_NOMINAL = _hom.PIXEL_SCALE_NOMINAL
PSF_BETA_SINGLE_EXP = _hom.PSF_BETA_SINGLE_EXP
SIGN_CONVENTION_NOTE = _hom.SIGN_CONVENTION_NOTE
build_seeing_mixture_coadd_psfs = _hom.build_seeing_mixture_coadd_psfs
compute_paired_crn_shear_bias = _hom.compute_paired_crn_shear_bias

BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
BURST28_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage1_real_sky_higher_moments.json")
W21_META_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w21_empirical_stacks_meta.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w22_stage2_balrog_m40.json")

TOMO_BINS = ("S1", "S2", "S3", "S4")
STAMP_SIZE = 51
PSF_SIZE = 51
G_TRUE = 0.02
PAIRS_PER_BIN_PER_STACK = 40  # 40 * 4 stacks = 160 pairs/bin/stratum; 36 stacks * 160 = 5,760 pairs
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
PSF_PRESCRIPTIONS = ("single_moffat", "swarp_stacked_exact", "swarp_stacked_realistic")


def log(msg: str, t0: float) -> None:
    print(f"[r1w22-s2 {time.time() - t0:6.1f}s] {msg}", flush=True)


def _load_dr1_morphology() -> dict[str, dict[str, np.ndarray]]:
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


def _single_exp_beta_for_seeing(iq_arcsec: float, seeing_xs: np.ndarray, seeing_ys: np.ndarray) -> float:
    dm40 = float(np.interp(iq_arcsec, seeing_xs, seeing_ys))
    return float(np.clip(PSF_BETA_SINGLE_EXP + dm40 / 0.0115, 2.5, 5.5))


def _run_gs_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    sigma_sky: np.ndarray,
    seeds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_obj = len(imgs)
    c = 0.5 * (STAMP_SIZE - 1)
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = PIXEL_SCALE_NOMINAL
    jacs[:, 1, 1] = PIXEL_SCALE_NOMINAL
    cens = np.full((n_obj, 2), c, dtype=np.float64)
    mks = np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=mks,
        psfs=psfs.astype(np.float32),
        jacobians=jacs,
        centres=cens,
        sigma=sigma_sky.astype(np.float64),
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=seeds.astype(np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(12.5, 500.0), size=(0.40, 9.0), delta=0.25),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    e1_raw = np.asarray(est.e[:, 0], dtype=np.float64)
    w = np.asarray(est.w, dtype=np.float64)
    rw11 = np.asarray(est.Rw[:, 0, 0], dtype=np.float64)
    flags = np.asarray(est.flags, dtype=np.int32)
    det = (flags == 0) & np.isfinite(e1_raw) & np.isfinite(rw11) & (w > 0.0)
    e1 = np.where(det, w * e1_raw, np.nan)
    r11 = np.where(det, rw11, np.nan)
    return e1, r11


def _run_mcal_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    sigma_sky: np.ndarray,
    seeds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_obj = len(imgs)
    c = 0.5 * (STAMP_SIZE - 1)
    jac = ngmix.DiagonalJacobian(row=c, col=c, scale=PIXEL_SCALE_NOMINAL)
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
        types=["noshear", "1p", "1m"],
        step=0.01,
        fixnoise=True,
    )
    e1_ns_raw = np.full(n_obj, np.nan, dtype=np.float64)
    r11_gam = np.full(n_obj, np.nan, dtype=np.float64)
    sel_ns = np.zeros(n_obj, dtype=bool)
    sel_1p = np.zeros(n_obj, dtype=bool)
    sel_1m = np.zeros(n_obj, dtype=bool)
    for i in range(n_obj):
        rng.seed(int(seeds[i]) & 0x7FFFFFFF)
        wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / max(float(sigma_sky[i]) ** 2, 1e-18), dtype=np.float64)
        p_arr = psfs[i].astype(np.float64)
        psf_obs = ngmix.Observation(image=p_arr, weight=np.ones_like(p_arr) * 1e6, jacobian=jac)
        obs = ngmix.Observation(image=imgs[i].astype(np.float64), weight=wt, jacobian=jac, psf=psf_obs)
        try:
            res, _ = boot.go(obs)
            ns = res["noshear"]
            p1 = res["1p"]
            m1 = res["1m"]
            t_psf_ns = float(res["noshear_psf"]["T"]) if "noshear_psf" in res else 0.25
            t_psf_1p = float(res["1p_psf"]["T"]) if "1p_psf" in res else t_psf_ns
            t_psf_1m = float(res["1m_psf"]["T"]) if "1m_psf" in res else t_psf_ns
            if ns["flags"] == 0 and p1["flags"] == 0 and m1["flags"] == 0:
                e1_ns_raw[i] = float(ns["g"][0])
                r11_gam[i] = float((p1["g"][0] - m1["g"][0]) / 0.02)
                sel_ns[i] = (float(ns["s2n"]) > 10.0) and (float(ns["T"]) / max(t_psf_ns, 1e-12) > 0.707)
                sel_1p[i] = (float(p1["s2n"]) > 10.0) and (float(p1["T"]) / max(t_psf_1p, 1e-12) > 0.707)
                sel_1m[i] = (float(m1["s2n"]) > 10.0) and (float(m1["T"]) / max(t_psf_1m, 1e-12) > 0.707)
        except Exception:
            continue
    # Add exact metacal selection response R_sel = (<e1>_{1p_sel} - <e1>_{1m_sel}) / 0.02
    r_sel = 0.0
    if np.sum(sel_1p) > 5 and np.sum(sel_1m) > 5:
        r_sel = float((np.nanmean(e1_ns_raw[sel_1p]) - np.nanmean(e1_ns_raw[sel_1m])) / 0.02)
    e1_out = np.where(sel_ns, e1_ns_raw, np.nan)
    r11_out = np.where(sel_ns, r11_gam + r_sel, np.nan)
    return e1_out, r11_out


def _process_one_stack(args: tuple[int, dict[str, Any], dict[str, dict[str, np.ndarray]], np.ndarray, np.ndarray]) -> dict[str, Any]:
    s_idx, stack, morph, seeing_xs, seeing_ys = args
    rng = np.random.default_rng(2026121850 + s_idx * 1009)

    iq = np.asarray(stack["iq_arcsec"], dtype=np.float64)
    e1 = np.asarray(stack["e1_psf"], dtype=np.float64)
    e2 = np.asarray(stack["e2_psf"], dtype=np.float64)
    w = np.asarray(stack["w_ivar"], dtype=np.float64)
    w = w / np.sum(w)

    betas_real = np.array([_single_exp_beta_for_seeing(float(x), seeing_xs, seeing_ys) for x in iq])
    psf_ideal = build_seeing_mixture_coadd_psfs(iq, e1, e2, w, beta_true=PSF_BETA_SINGLE_EXP, stamp_size=PSF_SIZE)
    psf_real = build_seeing_mixture_coadd_psfs(
        iq, e1, e2, w, beta_true=PSF_BETA_SINGLE_EXP, beta_single_exp_model=betas_real, stamp_size=PSF_SIZE
    )

    # True coadd PSF as GalSim InterpolatedImage for exact galaxy convolution
    gs_psf_true = galsim.InterpolatedImage(
        galsim.Image(psf_ideal["psf_true"], scale=PIXEL_SCALE_NOMINAL),
        flux=1.0,
    )
    psf_models = {
        "single_moffat": psf_ideal["psf_single_moffat"],
        "swarp_stacked_exact": psf_ideal["psf_swarp_stacked"],
        "swarp_stacked_realistic": psf_real["psf_swarp_stacked"],
    }

    sigma_coadd = 1.0
    n_pairs_tot = len(TOMO_BINS) * PAIRS_PER_BIN_PER_STACK
    # 2 arms (+g, -g) x 2 90-deg rotations = 4 stamps per pair
    n_stamps = n_pairs_tot * 4
    imgs = np.empty((n_stamps, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    sigma_arr = np.full(n_stamps, sigma_coadd, dtype=np.float64)
    bin_ids = np.empty(n_pairs_tot, dtype=np.int32)
    seeds = rng.integers(1, 2**30, size=n_stamps, dtype=np.int64)

    p_cursor = 0
    for bi, bname in enumerate(TOMO_BINS):
        mb = morph[bname]
        n_pop = len(mb["hlr"])
        pick = rng.integers(0, n_pop, size=PAIRS_PER_BIN_PER_STACK)
        phis = rng.uniform(0.0, math.pi, size=PAIRS_PER_BIN_PER_STACK)
        for k in range(PAIRS_PER_BIN_PER_STACK):
            hlr = float(mb["hlr"][pick[k]])
            n_s = float(mb["n"][pick[k]])
            e_mag = float(mb["e"][pick[k]])
            snr_t = float(mb["snr"][pick[k]])
            phi = float(phis[k])

            # Approximate Sersic as bulge+disk blend for fast GalSim rendering
            bulge_frac = float(np.clip((n_s - 1.0) / 3.0, 0.0, 1.0))
            base = (1.0 - bulge_frac) * galsim.Exponential(half_light_radius=hlr) + bulge_frac * galsim.DeVaucouleurs(
                half_light_radius=hlr
            )
            # Compute flux for target coadd SNR
            ref_im = galsim.Convolve(base, gs_psf_true).drawImage(nx=33, ny=33, scale=PIXEL_SCALE_NOMINAL).array
            flux = float(snr_t * sigma_coadd / max(math.sqrt(float(np.sum(ref_im * ref_im))), 1e-8))
            base = base.withFlux(flux)

            # Shared noise realization across +g / -g for CRN cancellation
            noise_rot0 = rng.normal(0.0, sigma_coadd, size=(STAMP_SIZE, STAMP_SIZE))
            noise_rot90 = rng.normal(0.0, sigma_coadd, size=(STAMP_SIZE, STAMP_SIZE))

            for rot_idx, (ang, n_img) in enumerate(((phi, noise_rot0), (phi + 0.5 * math.pi, noise_rot90))):
                g_int = base.shear(g1=e_mag * math.cos(2.0 * ang), g2=e_mag * math.sin(2.0 * ang))
                for sign_idx, g_s in enumerate((+G_TRUE, -G_TRUE)):
                    gal_s = g_int.shear(g1=g_s, g2=0.0)
                    im_s = (
                        galsim.Convolve(gal_s, gs_psf_true)
                        .drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE_NOMINAL)
                        .array.astype(np.float64)
                    )
                    imgs[p_cursor * 4 + rot_idx * 2 + sign_idx] = im_s + n_img
            bin_ids[p_cursor] = bi
            p_cursor += 1

    # Evaluate all 3 PSF prescriptions on the exact same noisy coadd stamps
    out_est: dict[str, dict[str, dict[str, np.ndarray]]] = {"gs_0.4_smooth": {}, "mcal_0.707": {}}
    for pname in PSF_PRESCRIPTIONS:
        psf_stack = np.broadcast_to(psf_models[pname][None, :, :], (n_stamps, PSF_SIZE, PSF_SIZE)).copy()
        e1_gs, r11_gs = _run_gs_batch(imgs, psf_stack, sigma_arr, seeds)
        e1_mc, r11_mc = _run_mcal_batch(imgs, psf_stack, sigma_arr, seeds)
        out_est["gs_0.4_smooth"][pname] = {"e1": e1_gs, "r11": r11_gs}
        out_est["mcal_0.707"][pname] = {"e1": e1_mc, "r11": r11_mc}

    return {
        "stratum": str(stack["stratum"]),
        "tile_key": int(stack["tile_key"]),
        "delta_iq": float(stack["delta_iq"]),
        "dm40_single_moffat": float(psf_ideal["residuals"]["single_moffat"]["delta_m40_t2"]),
        "dm40_swarp_real": float(psf_real["residuals"]["swarp_stacked"]["delta_m40_t2"]),
        "bin_ids": bin_ids,
        "est": out_est,
    }


def _aggregate_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_stacks": len(records),
        "delta_iq_mean": float(np.mean([r["delta_iq"] for r in records])),
        "dm40_single_moffat_mean": float(np.mean([r["dm40_single_moffat"] for r in records])),
        "dm40_swarp_real_mean": float(np.mean([r["dm40_swarp_real"] for r in records])),
        "estimators": {},
    }
    for est_name in ("gs_0.4_smooth", "mcal_0.707"):
        est_dict: dict[str, Any] = {}
        for pname in PSF_PRESCRIPTIONS:
            # Flatten across stacks, keeping (+g, -g) pairs for each 90-deg rotation
            e1_p_all, e1_m_all, r11_p_all, r11_m_all, b_all = [], [], [], [], []
            e1_p_ref, e1_m_ref, r11_p_ref, r11_m_ref = [], [], [], []
            for r in records:
                e1 = r["est"][est_name][pname]["e1"].reshape(-1, 2)
                r11 = r["est"][est_name][pname]["r11"].reshape(-1, 2)
                e1_r = r["est"][est_name]["swarp_stacked_exact"]["e1"].reshape(-1, 2)
                r11_r = r["est"][est_name]["swarp_stacked_exact"]["r11"].reshape(-1, 2)
                b_rep = np.repeat(r["bin_ids"], 2)
                e1_p_all.append(e1[:, 0])
                e1_m_all.append(e1[:, 1])
                r11_p_all.append(r11[:, 0])
                r11_m_all.append(r11[:, 1])
                e1_p_ref.append(e1_r[:, 0])
                e1_m_ref.append(e1_r[:, 1])
                r11_p_ref.append(r11_r[:, 0])
                r11_m_ref.append(r11_r[:, 1])
                b_all.append(b_rep)

            ep = np.concatenate(e1_p_all)
            em = np.concatenate(e1_m_all)
            rp = np.concatenate(r11_p_all)
            rm = np.concatenate(r11_m_all)
            ep_r = np.concatenate(e1_p_ref)
            em_r = np.concatenate(e1_m_ref)
            rp_r = np.concatenate(r11_p_ref)
            rm_r = np.concatenate(r11_m_ref)
            bs = np.concatenate(b_all)

            def _stats(mask: np.ndarray) -> dict[str, float]:
                st = compute_paired_crn_shear_bias(ep[mask], em[mask], rp[mask], rm[mask], g_true=G_TRUE)
                # Paired differential Delta m vs swarp_stacked_exact on common valid objects
                ok = (
                    mask
                    & np.isfinite(ep)
                    & np.isfinite(em)
                    & np.isfinite(rp)
                    & np.isfinite(rm)
                    & np.isfinite(ep_r)
                    & np.isfinite(em_r)
                    & np.isfinite(rp_r)
                    & np.isfinite(rm_r)
                )
                idx = np.flatnonzero(ok)
                if len(idx) >= 20:
                    k = min(20, len(idx))
                    splits = np.array_split(idx, k)
                    nm = ep[idx] - em[idx]
                    dn = rp[idx] + rm[idx]
                    nm_r = ep_r[idx] - em_r[idx]
                    dn_r = rp_r[idx] + rm_r[idx]
                    dm_val = float(
                        (np.sum(nm) / (G_TRUE * np.sum(dn))) - (np.sum(nm_r) / (G_TRUE * np.sum(dn_r)))
                    )
                    tnm, tdn = float(np.sum(nm)), float(np.sum(dn))
                    tnm_r, tdn_r = float(np.sum(nm_r)), float(np.sum(dn_r))
                    jk = np.empty(k, dtype=np.float64)
                    for j, sl in enumerate(splits):
                        m_j = (tnm - float(np.sum(ep[sl] - em[sl]))) / (G_TRUE * (tdn - float(np.sum(rp[sl] + rm[sl]))))
                        mr_j = (tnm_r - float(np.sum(ep_r[sl] - em_r[sl]))) / (
                            G_TRUE * (tdn_r - float(np.sum(rp_r[sl] + rm_r[sl])))
                        )
                        jk[j] = m_j - mr_j
                    dm_err = float(math.sqrt((k - 1.0) / k * float(np.sum((jk - np.mean(jk)) ** 2))))
                else:
                    dm_val, dm_err = float("nan"), float("nan")
                st["dm_vs_swarp_exact"] = dm_val
                st["dm_vs_swarp_exact_err"] = dm_err
                return st

            p_res: dict[str, Any] = {"all": _stats(np.ones(len(bs), dtype=bool))}
            for bi, bname in enumerate(TOMO_BINS):
                p_res[bname] = _stats(bs == bi)
            est_dict[pname] = p_res
        out["estimators"][est_name] = est_dict
    return out


def main() -> None:
    t0 = time.time()
    morph = _load_dr1_morphology()
    b28 = json.loads(BURST28_S1_JSON.read_text())
    seeing_table = b28["part1a_euclid_dr1_psfex_census"]["by_seeing"]
    seeing_xs = np.array([row["x_med"] for row in seeing_table], dtype=np.float64)
    seeing_ys = np.array([row["delta_m40_t2"] for row in seeing_table], dtype=np.float64)

    w21_meta = json.loads(W21_META_JSON.read_text())
    all_stacks = list(w21_meta["ladder_stacks"]) + list(w21_meta["empirical_selected_stacks"])
    log(
        f"Launching 90-deg CRN Balrog M_40 mitigation benchmark across {len(all_stacks)} stacks "
        f"({PAIRS_PER_BIN_PER_STACK} pairs/bin/stack, {N_WORKERS} workers)...",
        t0,
    )

    tasks = [(i, st, morph, seeing_xs, seeing_ys) for i, st in enumerate(all_stacks)]
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for rec in ex.map(_process_one_stack, tasks):
            records.append(rec)
            if len(records) % 6 == 0 or len(records) == len(all_stacks):
                log(f"Completed {len(records)}/{len(all_stacks)} stacks.", t0)

    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_stratum.setdefault(rec["stratum"], []).append(rec)

    ladder_agg = {s: _aggregate_group(by_stratum[s]) for s in sorted(by_stratum) if s.startswith("ladder_")}
    emp_strata = [s for s in ("Q1", "Q2", "Q3", "Q4", "P95_extreme") if s in by_stratum]
    emp_agg = {s: _aggregate_group(by_stratum[s]) for s in emp_strata}
    emp_q1_q4_records = [r for s in ("Q1", "Q2", "Q3", "Q4") if s in by_stratum for r in by_stratum[s]]
    emp_all_agg = _aggregate_group(emp_q1_q4_records)

    out = {
        "meta": {
            "wave": "river-1-wave22-stage2-balrog",
            "sign_convention": SIGN_CONVENTION_NOTE,
            "blinding": "STRICTLY Euclid DR1 Wide North galaxy morphology (burst9_dr1_empirical_samples.npz) + synthetic 90-deg CRN Balrog mocks. ZERO real UNIONS galaxy shear, ZERO Euclid Q1.",
            "pairs_per_bin_per_stack": PAIRS_PER_BIN_PER_STACK,
            "g_true": G_TRUE,
            "walltime_s": float(time.time() - t0),
        },
        "ladder": ladder_agg,
        "empirical_by_stratum": emp_agg,
        "empirical_survey_Q1_Q4_pooled": emp_all_agg,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_JSON} in {time.time() - t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
