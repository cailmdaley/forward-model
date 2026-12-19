#!/usr/bin/env python3
"""River 1 Wave 4 Pillar 2b: Strictly Blind Real-UNIONS v2.0.0 Smooth Stein vs Hard-Cut
Size-Split Null Diagnostics (PSF-star x galaxy leakage alpha, star-galaxy gamma_t/gamma_x,
and pure B-mode COSEBIs B_n).

HARD BLINDING WALL (STRICTLY ENFORCED):
- NEVER computes, returns, logs, or saves real-data galaxy-galaxy E-mode shear auto-spectra
  (xi_+, xi_-, E_n, Map^2, C_ell^EE) or real cosmology!
- Galaxy-galaxy correlations go EXCLUSIVELY through `narcissus.bmode_nulls.measure_blind_bmode_cosebis`,
  which discards xi_+/xi_- immediately in memory and returns ONLY pure B-mode COSEBIs B_n.
- Star-galaxy cross-correlations use PSF stars (psf_catalog_ngmix.fits) and local e_PSF only.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import treecorr
from astropy.io import fits
from scipy.stats import chi2 as chi2_dist

import importlib.util as _ilu

_bm_spec = _ilu.spec_from_file_location(
    "delta6_bmode_nulls",
    "/project/6001537/cmurray/holiday_watershed/narcissus-delta6/src/narcissus/bmode_nulls.py",
)
_bm_mod = _ilu.module_from_spec(_bm_spec)
sys.modules["delta6_bmode_nulls"] = _bm_mod
_bm_spec.loader.exec_module(_bm_mod)
chi2_pte = _bm_mod.chi2_pte
compute_log_cosebi_filters = _bm_mod.compute_log_cosebi_filters
measure_blind_bmode_cosebis = _bm_mod.measure_blind_bmode_cosebis
random_rotate_shear = _bm_mod.random_rotate_shear

from narcissus.measure import (  # noqa: E402
    SmoothSizeSplitSpec,
    evaluate_smooth_size_split_weights,
)

SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
PSF_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/psf_catalog_ngmix.fits")
SPEC_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_genshear_sizesplit_spec.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w4_real_unions_blind_sizesplit_nulls.json")

THREADS = int(os.environ.get("OMP_NUM_THREADS", "16"))
N_MODES = 20
NBINS_COSEBI = 500
BIN_SLOP_COSEBI = 4.0
N_ROT = 5


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def weighted_alpha_regression_jk(
    e1: np.ndarray,
    e2: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    w: np.ndarray,
    patch_id: np.ndarray,
    n_patches: int,
) -> dict[str, float]:
    """Compute weighted PSF leakage alpha = Cov(e, e_PSF) / Var(e_PSF) with HEALPix jackknife."""
    # Accumulate per-patch sufficient statistics in float64 (zero extra full-array copies)
    # Using np.bincount over patch_id (0 .. n_patches-1)
    sw = np.bincount(patch_id, weights=w, minlength=n_patches)
    se1 = np.bincount(patch_id, weights=w * e1, minlength=n_patches)
    se2 = np.bincount(patch_id, weights=w * e2, minlength=n_patches)
    sp1 = np.bincount(patch_id, weights=w * p1, minlength=n_patches)
    sp2 = np.bincount(patch_id, weights=w * p2, minlength=n_patches)
    se1p1 = np.bincount(patch_id, weights=w * e1 * p1, minlength=n_patches)
    se2p2 = np.bincount(patch_id, weights=w * e2 * p2, minlength=n_patches)
    sp1p1 = np.bincount(patch_id, weights=w * p1 * p1, minlength=n_patches)
    sp2p2 = np.bincount(patch_id, weights=w * p2 * p2, minlength=n_patches)

    def _from_sums(tw, te1, te2, tp1, tp2, te1p1, te2p2, tp1p1, tp2p2):
        tw = max(float(tw), 1e-12)
        me1, me2 = te1 / tw, te2 / tw
        mp1, mp2 = tp1 / tw, tp2 / tw
        cov1 = te1p1 / tw - me1 * mp1
        cov2 = te2p2 / tw - me2 * mp2
        var1 = max(tp1p1 / tw - mp1 * mp1, 1e-12)
        var2 = max(tp2p2 / tw - mp2 * mp2, 1e-12)
        a1 = cov1 / var1
        a2 = cov2 / var2
        return float(a1), float(a2), float(0.5 * (a1 + a2)), float(me1), float(me2)

    tot = [float(x.sum()) for x in (sw, se1, se2, sp1, sp2, se1p1, se2p2, sp1p1, sp2p2)]
    a1, a2, am, c1, c2 = _from_sums(*tot)

    # Jackknife over populated patches
    valid_p = np.flatnonzero(sw > 0.0)
    n_jk = len(valid_p)
    ja1 = np.empty(n_jk, dtype=np.float64)
    ja2 = np.empty(n_jk, dtype=np.float64)
    jam = np.empty(n_jk, dtype=np.float64)
    for i, p in enumerate(valid_p):
        lo = [t - float(arr[p]) for t, arr in zip(tot, (sw, se1, se2, sp1, sp2, se1p1, se2p2, sp1p1, sp2p2))]
        ja1[i], ja2[i], jam[i], _, _ = _from_sums(*lo)

    fac = (n_jk - 1.0) / max(n_jk, 1)
    return {
        "w_sum": float(tot[0]),
        "n_jk_patches": int(n_jk),
        "alpha_1": a1,
        "alpha_1_err": float(np.sqrt(fac * np.sum((ja1 - np.mean(ja1)) ** 2))),
        "alpha_2": a2,
        "alpha_2_err": float(np.sqrt(fac * np.sum((ja2 - np.mean(ja2)) ** 2))),
        "alpha_mean": am,
        "alpha_mean_err": float(np.sqrt(fac * np.sum((jam - np.mean(jam)) ** 2))),
        "c1_mean": c1,
        "c2_mean": c2,
        "jk_alpha_mean": jam,  # internal for correlated Delta-alpha error
    }


def build_weighted_cat(
    ra: np.ndarray,
    dec: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    w: np.ndarray,
    keep_mask: np.ndarray | None = None,
    keep_thresh: float = 1e-2,
) -> tuple[treecorr.Catalog, dict[str, float]]:
    """Build mean-subtracted TreeCorr catalog keeping entries with weight > keep_thresh."""
    if keep_mask is not None:
        idx = np.flatnonzero(keep_mask & (w > 0.0))
    else:
        idx = np.flatnonzero(w > keep_thresh)
    wk = w[idx].astype(np.float64)
    wsum = max(float(wk.sum()), 1e-12)
    e1k = e1[idx].astype(np.float64)
    e2k = e2[idx].astype(np.float64)
    c1 = float(np.dot(wk, e1k) / wsum)
    c2 = float(np.dot(wk, e2k) / wsum)
    g1 = e1k - c1
    g2 = e2k - c2
    sig_e = float(np.sqrt(0.5 * np.dot(wk, g1 * g1 + g2 * g2) / wsum))
    neff = float((wsum ** 2) / max(float(np.dot(wk, wk)), 1e-12))
    cat = treecorr.Catalog(
        ra=ra[idx].astype(np.float64),
        dec=dec[idx].astype(np.float64),
        g1=g1,
        g2=g2,
        w=wk,
        ra_units="deg",
        dec_units="deg",
    )
    return cat, {"n_obj": int(len(idx)), "n_eff": neff, "w_sum": wsum, "c1": c1, "c2": c2, "sigma_e": sig_e}


def measure_star_galaxy_nulls(
    cat_star_g: treecorr.Catalog,
    cat_star_pos: treecorr.Catalog,
    cat_gal: treecorr.Catalog,
    xi_pp: np.ndarray,
) -> dict[str, object]:
    """Strictly blind star x galaxy cross-correlations:
    1) Scale-dependent PSF leakage alpha(theta) = xi_+^{gp}(theta) / xi_+^{pp}(theta)
    2) Star-centred tangential & cross shear gamma_t(theta), gamma_x(theta) around PSF stars.
    """
    # 1. GGCorrelation(star, galaxy) -> strictly PSF-star x galaxy (NEVER galaxy x galaxy!)
    gg_gp = treecorr.GGCorrelation(
        min_sep=0.5, max_sep=250.0, nbins=12, sep_units="arcmin", bin_slop=0.5, num_threads=THREADS
    )
    gg_gp.process(cat_star_g, cat_gal)
    alpha_th = gg_gp.xip / np.where(np.abs(xi_pp) > 1e-12, xi_pp, np.nan)
    alpha_err = np.sqrt(np.maximum(gg_gp.varxip, 0.0)) / np.where(np.abs(xi_pp) > 1e-12, np.abs(xi_pp), np.nan)

    # 2. NGCorrelation(star_positions, galaxy_shear) -> tangential & cross shear around PSF stars
    ng = treecorr.NGCorrelation(
        min_sep=0.5, max_sep=250.0, nbins=12, sep_units="arcmin", bin_slop=0.5, num_threads=THREADS
    )
    ng.process(cat_star_pos, cat_gal)
    gt = np.asarray(ng.xi, dtype=np.float64)
    gx = np.asarray(ng.xi_im, dtype=np.float64)
    g_err = np.sqrt(np.maximum(np.asarray(ng.varxi, dtype=np.float64), 1e-30))
    chi2_gt = float(np.sum((gt / g_err) ** 2))
    chi2_gx = float(np.sum((gx / g_err) ** 2))
    dof = int(len(gt))
    return {
        "theta_arcmin": [float(x) for x in gg_gp.meanr],
        "xi_gp_plus": [float(x) for x in gg_gp.xip],
        "xi_gp_plus_err": [float(x) for x in np.sqrt(np.maximum(gg_gp.varxip, 0.0))],
        "alpha_theta": [float(x) if np.isfinite(x) else None for x in alpha_th],
        "alpha_theta_err": [float(x) if np.isfinite(x) else None for x in alpha_err],
        "gamma_t_star": [float(x) for x in gt],
        "gamma_x_star": [float(x) for x in gx],
        "gamma_star_err": [float(x) for x in g_err],
        "chi2_gamma_t": chi2_gt,
        "pte_gamma_t": float(chi2_dist.sf(chi2_gt, dof)),
        "chi2_gamma_x": chi2_gx,
        "pte_gamma_x": float(chi2_dist.sf(chi2_gx, dof)),
        "dof": dof,
    }


def main() -> None:
    t0 = time.time()
    log(f"Starting River 1 Wave 4 Pillar 2b (Strictly blind real UNIONS v2.0.0 size-split nulls, {THREADS} threads)")
    spec = SmoothSizeSplitSpec.from_dict(json.loads(SPEC_JSON.read_text()))

    # Load real UNIONS v2.0.0 tomographic galaxies (TOM_BIN_ID > 0 -> 84.7M galaxies)
    log(f"Loading {SHAPE_FITS}...")
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        tomo = np.asarray(d["TOM_BIN_ID"], dtype=np.int16)
        keep = tomo > 0
        ra = np.asarray(d["RA"][keep], dtype=np.float64)
        dec = np.asarray(d["Dec"][keep], dtype=np.float64)
        e1 = np.asarray(d["e1"][keep], dtype=np.float32)
        e2 = np.asarray(d["e2"][keep], dtype=np.float32)
        w_des = np.asarray(d["w_des"][keep], dtype=np.float32)
        p1 = np.asarray(d["e1_PSF"][keep], dtype=np.float32)
        p2 = np.asarray(d["e2_PSF"][keep], dtype=np.float32)
        sr = np.asarray(d["SIZE_RATIO"][keep], dtype=np.float32)
        snr = np.asarray(d["SNR"][keep], dtype=np.float32)
        tomo = tomo[keep]
    n_gal = len(ra)
    log(f"Loaded {n_gal:,} tomographic UNIONS v2.0.0 galaxies in {time.time()-t0:.1f}s")

    # Compute smooth Stein size-split weights & hard-cut size-split weights
    stein_w = evaluate_smooth_size_split_weights(snr, sr, spec)
    w_smooth_sm = (w_des.astype(np.float64) * stein_w["small"]).astype(np.float32)
    w_smooth_lg = (w_des.astype(np.float64) * stein_w["large"]).astype(np.float32)

    m_snr_hard = (snr >= spec.snr_min) & (snr <= spec.snr_max) & (sr >= spec.t_min) & (sr <= spec.t_max)
    w_hard_sm = np.where(m_snr_hard & (sr <= spec.t_split), w_des, 0.0).astype(np.float32)
    w_hard_lg = np.where(m_snr_hard & (sr > spec.t_split), w_des, 0.0).astype(np.float32)

    # HEALPix Nside=8 jackknife patches (~64-120 populated patches across UNIONS footprint)
    nside_jk = 8
    pix_jk = hp.ang2pix(nside_jk, np.radians(90.0 - dec), np.radians(ra))
    uniq_pix, patch_id = np.unique(pix_jk, return_inverse=True)
    n_patches = len(uniq_pix)
    log(f"Assigned {n_patches} HEALPix Nside={nside_jk} jackknife patches")

    # 1. Direct PSF leakage alpha_small, alpha_large, Delta_alpha (all-tomo + per tomo bin)
    log("Computing direct PSF leakage alpha (smooth Stein vs hard-cut, all-tomo + per tomo bin)...")
    alpha_reg: dict[str, Any] = {}
    for scope_name, scope_mask in [
        ("all_tomo", np.ones(n_gal, dtype=bool)),
        ("bin1", tomo == 1),
        ("bin2", tomo == 2),
        ("bin3", tomo == 3),
        ("bin4", tomo == 4),
    ]:
        sub = {}
        jk_store = {}
        for mode_name, w_arr in [
            ("hard_small", w_hard_sm),
            ("hard_large", w_hard_lg),
            ("smooth_small", w_smooth_sm),
            ("smooth_large", w_smooth_lg),
        ]:
            ws = np.where(scope_mask, w_arr, 0.0)
            r = weighted_alpha_regression_jk(e1, e2, p1, p2, ws, patch_id, n_patches)
            jk_store[mode_name] = r.pop("jk_alpha_mean")
            sub[mode_name] = r

        # Correlated jackknife error on Delta_alpha = alpha_large - alpha_small
        for fam in ("hard", "smooth"):
            js = jk_store[f"{fam}_small"]
            jl = jk_store[f"{fam}_large"]
            n_jk = min(len(js), len(jl))
            da = sub[f"{fam}_large"]["alpha_mean"] - sub[f"{fam}_small"]["alpha_mean"]
            if len(js) == len(jl) and n_jk > 2:
                jd = jl - js
                da_err = float(np.sqrt(((n_jk - 1.0) / n_jk) * np.sum((jd - np.mean(jd)) ** 2)))
            else:
                da_err = float(np.hypot(sub[f"{fam}_large"]["alpha_mean_err"], sub[f"{fam}_small"]["alpha_mean_err"]))
            sub[f"{fam}_delta_alpha"] = {
                "delta_alpha": float(da),
                "delta_alpha_err": da_err,
                "snr": float(abs(da) / max(da_err, 1e-12)),
            }
        alpha_reg[scope_name] = sub
        log(
            f"  {scope_name}: hard α=({sub['hard_small']['alpha_mean']:+.4f}, {sub['hard_large']['alpha_mean']:+.4f}) "
            f"Δα={sub['hard_delta_alpha']['delta_alpha']:+.4f}±{sub['hard_delta_alpha']['delta_alpha_err']:.4f} | "
            f"smooth α=({sub['smooth_small']['alpha_mean']:+.4f}, {sub['smooth_large']['alpha_mean']:+.4f}) "
            f"Δα={sub['smooth_delta_alpha']['delta_alpha']:+.4f}±{sub['smooth_delta_alpha']['delta_alpha_err']:.4f}"
        )

    # 2. Spatial PSF-star x galaxy cross-correlations (strictly star x galaxy!)
    log(f"Loading PSF star catalogue {PSF_FITS}...")
    with fits.open(PSF_FITS, memmap=True) as hdul:
        ds = hdul[1].data
        s_ra = np.asarray(ds["RA"], dtype=np.float64)
        s_dec = np.asarray(ds["Dec"], dtype=np.float64)
        s_e1 = np.asarray(ds["e1"], dtype=np.float64)
        s_e2 = np.asarray(ds["e2"], dtype=np.float64)
    s_ok = np.isfinite(s_ra) & np.isfinite(s_dec) & np.isfinite(s_e1) & np.isfinite(s_e2)
    s_ra, s_dec, s_e1, s_e2 = s_ra[s_ok], s_dec[s_ok], s_e1[s_ok], s_e2[s_ok]
    s_e1 -= np.mean(s_e1)
    s_e2 -= np.mean(s_e2)
    log(f"Loaded {len(s_ra):,} PSF stars; computing star-star xi_+^pp(theta)...")
    cat_star_g = treecorr.Catalog(ra=s_ra, dec=s_dec, g1=s_e1, g2=s_e2, ra_units="deg", dec_units="deg")
    cat_star_pos = treecorr.Catalog(ra=s_ra, dec=s_dec, ra_units="deg", dec_units="deg")
    gg_pp = treecorr.GGCorrelation(
        min_sep=0.5, max_sep=250.0, nbins=12, sep_units="arcmin", bin_slop=0.5, num_threads=THREADS
    )
    gg_pp.process(cat_star_g)
    xi_pp = np.asarray(gg_pp.xip, dtype=np.float64)

    # Pre-compute exact log-COSEBI filters for [0.5', 250'] and [5.0', 250']
    log("Building exact log-COSEBI filters for [0.5', 250'] and [5.0', 250']...")
    filt_full = compute_log_cosebi_filters(0.5, 250.0, n_modes=N_MODES)
    filt_cut5 = compute_log_cosebi_filters(5.0, 250.0, n_modes=N_MODES)

    star_gal_res: dict[str, Any] = {"xi_pp_theta_arcmin": [float(x) for x in gg_pp.meanr], "xi_pp": [float(x) for x in xi_pp]}
    bmode_res: dict[str, Any] = {}

    for mode_name, w_arr, kmask in [
        ("hard_small", w_hard_sm, w_hard_sm > 0.0),
        ("hard_large", w_hard_lg, w_hard_lg > 0.0),
        ("smooth_small", w_smooth_sm, stein_w["small"] > 0.01),
        ("smooth_large", w_smooth_lg, stein_w["large"] > 0.01),
    ]:
        ts = time.time()
        log(f"Processing {mode_name}: star-galaxy leakage/shear + strictly blind B-mode COSEBIs...")
        cat_g, meta_g = build_weighted_cat(ra, dec, e1, e2, w_arr, keep_mask=kmask)

        # Star x galaxy cross-correlations (strictly blind!)
        sg = measure_star_galaxy_nulls(cat_star_g, cat_star_pos, cat_g, xi_pp)
        star_gal_res[mode_name] = sg

        # Pure B-mode COSEBIs ONLY (measure_blind_bmode_cosebis discards E-mode in memory!)
        bm_full = measure_blind_bmode_cosebis(
            cat_g, theta_min=0.5, theta_max=250.0, n_modes=N_MODES,
            nbins=NBINS_COSEBI, bin_slop=BIN_SLOP_COSEBI,
            num_threads=THREADS, filters=filt_full, compute_mx2=False,
        )
        bm_cut5 = measure_blind_bmode_cosebis(
            cat_g, theta_min=5.0, theta_max=250.0, n_modes=N_MODES,
            nbins=NBINS_COSEBI, bin_slop=BIN_SLOP_COSEBI,
            num_threads=THREADS, filters=filt_cut5, compute_mx2=False,
        )
        bmode_res[mode_name] = {
            "meta": meta_g,
            "full_0p5_250": {
                "B_n": [float(x) for x in bm_full["B_n"]],
                "B_n_err_sn": [float(x) for x in bm_full["B_n_err_sn"]],
                "stats_n6": bm_full["stats_n6"],
                "stats_n20": bm_full["stats_all"],
                "max_abs_snr_n6": float(np.max(np.abs(bm_full["B_n"][:6] / np.maximum(bm_full["B_n_err_sn"][:6], 1e-30)))),
            },
            "cut5_5p0_250": {
                "B_n": [float(x) for x in bm_cut5["B_n"]],
                "B_n_err_sn": [float(x) for x in bm_cut5["B_n_err_sn"]],
                "stats_n6": bm_cut5["stats_n6"],
                "stats_n20": bm_cut5["stats_all"],
                "max_abs_snr_n6": float(np.max(np.abs(bm_cut5["B_n"][:6] / np.maximum(bm_cut5["B_n_err_sn"][:6], 1e-30)))),
            },
        }
        log(
            f"  {mode_name} ({time.time()-ts:.1f}s): "
            f"star γ_t p={sg['pte_gamma_t']:.3f}, γ_× p={sg['pte_gamma_x']:.3f} | "
            f"B_n[0.5'-250'] n6 χ²={bm_full['stats_n6']['chi2']:.2f} (p={bm_full['stats_n6']['pte']:.3f}), "
            f"n20 χ²={bm_full['stats_all']['chi2']:.2f} (p={bm_full['stats_all']['pte']:.3f}) | "
            f"B_n[5'-250'] n6 χ²={bm_cut5['stats_n6']['chi2']:.2f} (p={bm_cut5['stats_n6']['pte']:.3f})"
        )
        del cat_g, bm_full, bm_cut5
        gc.collect()

    # Save primary results immediately before random-rotation validation
    out = {
        "strictly_blind_guarantee": "ZERO real galaxy-galaxy E-mode shear auto-spectra (xi_+, xi_-, E_n, Map^2, C_ell^EE) computed, stored, or logged.",
        "n_galaxies_tomo": int(n_gal),
        "n_psf_stars": int(len(s_ra)),
        "smooth_size_split_spec": spec.to_dict(),
        "direct_psf_leakage_alpha": alpha_reg,
        "star_galaxy_cross_nulls": star_gal_res,
        "pure_bmode_cosebis": bmode_res,
        "random_rotation_validation": {},
        "runtime_s": float(time.time() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved primary blind null results to {OUT_JSON}")

    # 3. Empirical 5x random-rotation validation on smooth_small & smooth_large B_n[0.5'-250']
    log(f"Running {N_ROT}x random-rotation null validation on smooth_small and smooth_large B_n...")
    rot_validation: dict[str, Any] = {}
    for mode_name, w_arr, kmask, seed_r in [
        ("smooth_small", w_smooth_sm, stein_w["small"] > 0.01, 20261241),
        ("smooth_large", w_smooth_lg, stein_w["large"] > 0.01, 20261242),
    ]:
        idx = np.flatnonzero(kmask & (w_arr > 0.0))
        ra_k, dec_k, wk = ra[idx], dec[idx], w_arr[idx].astype(np.float64)
        wsum = float(wk.sum())
        g1_0 = (e1[idx].astype(np.float64) - float(np.dot(wk, e1[idx]) / wsum)).astype(np.float32)
        g2_0 = (e2[idx].astype(np.float64) - float(np.dot(wk, e2[idx]) / wsum)).astype(np.float32)
        rng = np.random.default_rng(seed_r)
        bn_rots = np.empty((N_ROT, N_MODES), dtype=np.float64)
        for r in range(N_ROT):
            g1r, g2r = random_rotate_shear(g1_0, g2_0, rng)
            cat_r = treecorr.Catalog(ra=ra_k, dec=dec_k, g1=g1r, g2=g2r, w=wk, ra_units="deg", dec_units="deg")
            rr = measure_blind_bmode_cosebis(
                cat_r, theta_min=0.5, theta_max=250.0, n_modes=N_MODES,
                nbins=NBINS_COSEBI, bin_slop=BIN_SLOP_COSEBI,
                num_threads=THREADS, filters=filt_full, compute_mx2=False,
            )
            bn_rots[r] = rr["B_n"]
            del cat_r, rr, g1r, g2r
            gc.collect()
        emp_std = np.std(bn_rots, axis=0, ddof=1)
        sn_std = np.asarray(bmode_res[mode_name]["full_0p5_250"]["B_n_err_sn"], dtype=np.float64)
        rot_validation[mode_name] = {
            "n_rot": int(N_ROT),
            "median_std_ratio_emp_to_sn_n6": float(np.median(emp_std[:6] / np.maximum(sn_std[:6], 1e-30))),
            "median_std_ratio_emp_to_sn_n20": float(np.median(emp_std / np.maximum(sn_std, 1e-30))),
            "emp_std_n6": [float(x) for x in emp_std[:6]],
        }
        log(f"  {mode_name} rot validation: emp/sn std ratio n6={rot_validation[mode_name]['median_std_ratio_emp_to_sn_n6']:.3f}")

    out = {
        "strictly_blind_guarantee": "ZERO real galaxy-galaxy E-mode shear auto-spectra (xi_+, xi_-, E_n, Map^2, C_ell^EE) computed, stored, or logged.",
        "n_galaxies_tomo": int(n_gal),
        "n_psf_stars": int(len(s_ra)),
        "smooth_size_split_spec": spec.to_dict(),
        "direct_psf_leakage_alpha": alpha_reg,
        "star_galaxy_cross_nulls": star_gal_res,
        "pure_bmode_cosebis": bmode_res,
        "random_rotation_validation": rot_validation,
        "runtime_s": float(time.time() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"DONE in {time.time()-t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
