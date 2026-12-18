#!/usr/bin/env python3
"""River 1 Wave 13 Pillar 2: Held-out real UNIONS MegaCam (16,872 exposures)
validation through Cail's `narcissus.images.psf.scoring` metrics.

Uses the strictly night-disjoint / Euclid DR1 Wide North (184 deg^2, STRICTLY DR1 —
ZERO Euclid Q1, ZERO real UNIONS galaxy shear!) clean isolated star split from River 1 Wave 7:
  - Fits the 40-CCD static PSF template (16x8, shrink_n0=20, t_mode='additive') strictly on
    all UNIONS nights disjoint from the held-out Euclid DR1 Wide North exposures.
  - On the held-out real UNIONS MegaCam exposures overlapping Euclid DR1 Wide North, evaluates:
      1. psfex_deg3 (`fit_predict_poly_ccd(degree=3)`)
      2. psfex_deg2 (`fit_predict_poly_ccd(degree=2)`)
      3. fp6_gp8 (`fit_predict_fp6_gp8`, Cail's best `psf.benchmark` estimator)
      4. static_res_deg1 (`fit_predict_static_res_deg1` with night-disjoint 40-CCD template)
      5. static_res_rbf (`fit_predict_static_res_rbf` with night-disjoint 40-CCD template)
      6. static_res_rbf_fp (`fit_predict_static_res_rbf_fp` with night-disjoint 40-CCD template)
  - Scores every estimator through Cail's `narcissus.images.psf.scoring`:
    `closure` (frames: jitter, optics, atmosphere, chip_edge, white), `rho_statistics`
    (Rowe rho1..rho5), `shrinkage_bias`, `shear_bias_from_rho`, and stratified by sparse
    CCDs (N_star_train/CCD <= 15) vs all CCDs and CCD edge vs interior.

HARD BLINDING WALL: Strictly PSFEx stars + Euclid DR1 pure star/galaxy classification ONLY.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import numpy as np
from scipy.spatial import cKDTree

from narcissus.images.psf import (
    build_static_template_from_stars,
    closure,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    fit_predict_psfex_tuned,
    fit_predict_static_res_deg1,
    fit_predict_static_res_gp8,
    fit_predict_static_res_gp8_eb,
    fit_predict_static_res_gp8_warm,
    fit_predict_static_res_rbf_fp,
    moments_to_et,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
DR1_NORTH_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w17_real_megacam_scoring.json")


def _unit_vec(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_r = np.deg2rad(ra_deg)
    dec_r = np.deg2rad(dec_deg)
    cosd = np.cos(dec_r)
    return np.column_stack([cosd * np.cos(ra_r), cosd * np.sin(ra_r), np.sin(dec_r)])


def _chord(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _tangent_uv_arcmin(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    ra0_deg: np.ndarray,
    dec0_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (ra, dec) to local tangent plane (u, v) in arcminutes around (ra0, dec0)."""
    dra = ((ra_deg - ra0_deg + 180.0) % 360.0) - 180.0
    u_arcmin = dra * np.cos(np.deg2rad(dec0_deg)) * 60.0
    v_arcmin = (dec_deg - dec0_deg) * 60.0
    return u_arcmin, v_arcmin


def _load_dr1_clean_star_mask(ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, int]:
    """Match UNIONS PSF stars against Euclid DR1 Wide North (STRICTLY DR1, zero Q1)."""
    fits_files = sorted(DR1_NORTH_H225_DIR.glob("*.fits"))
    if not fits_files:
        raise FileNotFoundError(f"No DR1 FITS files found in {DR1_NORTH_H225_DIR}")

    is_dr1_clean = np.zeros(len(ra), dtype=bool)
    dr1_matched_indices: list[np.ndarray] = []
    max_chord = _chord(1.5)

    for fp in fits_files:
        with fits.open(fp, memmap=True) as hdul:
            dat = hdul[1].data
            d_ra = np.asarray(dat["m_right_ascension"], dtype=np.float64)
            d_dec = np.asarray(dat["m_declination"], dtype=np.float64)
            d_plp = np.asarray(dat["m_point_like_prob"], dtype=np.float64)
            d_ext = np.asarray(dat["m_extended_flag"], dtype=np.int32)
        m_box = (
            (ra >= float(d_ra.min()) - 0.05)
            & (ra <= float(d_ra.max()) + 0.05)
            & (dec >= float(d_dec.min()) - 0.05)
            & (dec <= float(d_dec.max()) + 0.05)
        )
        idx_box = np.flatnonzero(m_box)
        if len(idx_box) == 0:
            continue
        tree = cKDTree(_unit_vec(d_ra, d_dec))
        dists, inds = tree.query(_unit_vec(ra[idx_box], dec[idx_box]), k=2, distance_upper_bound=max_chord, workers=4)
        d1_arc = 2.0 * np.arcsin(np.clip(dists[:, 0] / 2.0, 0.0, 1.0)) * (180.0 / np.pi) * 3600.0
        d2_arc = 2.0 * np.arcsin(np.clip(dists[:, 1] / 2.0, 0.0, 1.0)) * (180.0 / np.pi) * 3600.0
        matched = np.isfinite(d1_arc) & (d1_arc <= 0.7) & (inds[:, 0] < len(d_ra))
        if not np.any(matched):
            continue
        s_m = idx_box[matched]
        i1 = inds[matched, 0]
        has_pair = np.isfinite(d2_arc[matched]) & (d2_arc[matched] <= 1.5) & (inds[matched, 1] < len(d_ra))
        is_clean = (d_plp[i1] >= 0.5) & (d_ext[i1] != 1) & (~has_pair)
        dr1_matched_indices.append(s_m)
        if np.any(is_clean):
            is_dr1_clean[s_m[is_clean]] = True

    n_matched_total = int(len(np.unique(np.concatenate(dr1_matched_indices)))) if dr1_matched_indices else 0
    return is_dr1_clean, n_matched_total


def _summarize_closure(
    rep: dict[str, Any],
    true_et: np.ndarray,
    mod_et: np.ndarray,
    edge_frac: np.ndarray,
    is_sparse_ccd: np.ndarray,
) -> dict[str, Any]:
    de1 = true_et[:, 1] - mod_et[:, 1]
    de2 = true_et[:, 2] - mod_et[:, 2]
    dT_f = (true_et[:, 0] - mod_et[:, 0]) / np.maximum(true_et[:, 0], 1e-6)
    de_rms_all = float(np.sqrt(0.5 * np.mean(de1**2 + de2**2)))
    dT_rms_all = float(np.sqrt(np.mean(dT_f**2)))

    m_edge = edge_frac < 0.10
    m_int = edge_frac >= 0.10
    rms_edge = float(np.sqrt(0.5 * np.mean(de1[m_edge] ** 2 + de2[m_edge] ** 2))) if np.any(m_edge) else float("nan")
    rms_int = float(np.sqrt(0.5 * np.mean(de1[m_int] ** 2 + de2[m_int] ** 2))) if np.any(m_int) else float("nan")

    rms_sparse = (
        float(np.sqrt(0.5 * np.mean(de1[is_sparse_ccd] ** 2 + de2[is_sparse_ccd] ** 2)))
        if np.any(is_sparse_ccd)
        else float("nan")
    )
    dT_sparse = (
        float(np.sqrt(np.mean(dT_f[is_sparse_ccd] ** 2))) if np.any(is_sparse_ccd) else float("nan")
    )

    f = rep["frames"]
    sb = rep["shear_bias"]
    sh = rep["shrinkage_bias"]
    rho = rep.get("rho") or {}
    rho_out = {}
    th = np.asarray(rho.get("theta_arcmin", []), dtype=np.float64)
    for k in ("rho1", "rho2", "rho3", "rho4", "rho5"):
        if k in rho and rho[k] is not None:
            xip = np.asarray(rho[k], dtype=np.float64)
            band = (th >= 1.0) & (th <= 10.0) & np.isfinite(xip)
            rho_out[f"{k}_mean_1_10"] = float(np.mean(xip[band])) if np.any(band) else float("nan")
            rho_out[f"{k}_abs_max"] = float(np.nanmax(np.abs(xip))) if np.any(np.isfinite(xip)) else float("nan")
        else:
            rho_out[f"{k}_mean_1_10"] = float("nan")
            rho_out[f"{k}_abs_max"] = float("nan")

    return {
        "n_test_stars": int(len(de1)),
        "n_sparse_test_stars": int(np.sum(is_sparse_ccd)),
        "rms_e": float(f["total"]["rms_e"]),
        "rms_e_direct": de_rms_all,
        "rms_dT_over_T": float(f["total"]["rms"][0]),
        "rms_dT_over_T_direct": dT_rms_all,
        "rms_e_sparse_ccd": rms_sparse,
        "rms_dT_over_T_sparse_ccd": dT_sparse,
        "rms_e_edge": rms_edge,
        "rms_e_interior": rms_int,
        "edge_to_interior_ratio": float(rms_edge / max(rms_int, 1e-12)),
        "edge_jump_rms_e": float(f["atmosphere"]["chip_edge"]["edge_jump_rms_e"]),
        "optics_rms_e": float(f["optics"]["rms_e_unbiased"]),
        "jitter_rms_e": float(f["jitter"]["rms_e"]),
        "white_rms_e": float(f["white"]["rms_e"]),
        "shrinkage_slope_e": float(sh["slope_e"]),
        "rounding_at_3x_rms": float(sh["rounding_at_3x_rms"]),
        "additive_shear_rms": float(sb["additive_shear_rms"]),
        "multiplicative_bias": float(sb["multiplicative_bias"]),
        "multiplicative_rms": float(sb["multiplicative_rms"]),
        "delta_xi_plus_1_10_arcmin": float(sb["delta_xi_plus_1_10_arcmin"]),
        "mean_dT_over_T": float(np.mean(dT_f)),
        "mean_de1": float(np.mean(de1)),
        "mean_de2": float(np.mean(de2)),
        "std_de1": float(np.std(de1)),
        "std_de2": float(np.std(de2)),
        "rho": rho_out,
    }


def main() -> None:
    t0 = time.time()
    print("=== River 1 Wave 13 Pillar 2: Real UNIONS MegaCam Held-Out Scoring ===", flush=True)

    meta = np.load(META_PATH, allow_pickle=True)
    exp_night = meta["night"].astype(np.int64)
    exp_ra0 = meta["ra0"].astype(np.float64)
    exp_dec0 = meta["dec0"].astype(np.float64)
    exp_phi_wind = meta["phi_wind"].astype(np.float64)

    s = np.load(STARS_PATH)
    exp_raw = s["exp"].astype(np.int32)
    ccd_raw = s["ccd"].astype(np.int16)
    p1_raw, p2_raw = s["p1"].astype(np.float64), s["p2"].astype(np.float64)
    q1_raw, q2_raw = s["q1"].astype(np.float64), s["q2"].astype(np.float64)
    Tp_raw, dT_raw = s["Tp"].astype(np.float64), s["dT"].astype(np.float64)
    T_raw = Tp_raw / np.clip(1.0 - dT_raw, 0.5, 1.5)
    e1_raw, e2_raw = p1_raw + q1_raw, p2_raw + q2_raw
    snr_raw = s["snr"].astype(np.float64)

    ok = (
        np.isfinite(T_raw)
        & np.isfinite(e1_raw)
        & np.isfinite(e2_raw)
        & np.isfinite(snr_raw)
        & (snr_raw > 5.0)
        & (Tp_raw > 0.02)
        & (Tp_raw < 1.5)
        & (np.abs(dT_raw) < 0.35)
        & (np.abs(q1_raw) < 0.25)
        & (np.abs(q2_raw) < 0.25)
        & (ccd_raw >= 0)
        & (ccd_raw < 40)
    )
    exp = exp_raw[ok]
    ccd = ccd_raw[ok]
    x = s["x"][ok].astype(np.float64)
    y = s["y"][ok].astype(np.float64)
    ra = s["ra"][ok].astype(np.float64)
    dec = s["dec"][ok].astype(np.float64)
    snr = snr_raw[ok]
    T, e1, e2 = T_raw[ok], e1_raw[ok], e2_raw[ok]
    print(f"Loaded {len(exp):,} clean UNIONS PSF stars across {len(np.unique(exp)):,} exposures", flush=True)

    # Match against Euclid DR1 Wide North clean isolated stars (STRICTLY DR1, zero Q1)
    is_dr1_clean, n_dr1_matched = _load_dr1_clean_star_mask(ra, dec)
    dr1_exps = np.unique(exp[is_dr1_clean])
    # Select held-out exposures with >= 150 DR1-confirmed clean stars (for rich cross-CCD evaluation)
    exp_dr1_counts = np.bincount(exp[is_dr1_clean], minlength=len(exp_night))
    cand_exps = np.flatnonzero(exp_dr1_counts >= 150)
    # Sort deterministically and take 40 diverse held-out exposures spanning nights & star densities
    rng = np.random.default_rng(20261217)
    n_eval_exp = min(40, len(cand_exps))
    eval_exps = np.sort(rng.choice(cand_exps, size=n_eval_exp, replace=False))
    eval_nights = np.unique(exp_night[eval_exps])
    print(
        f"DR1 Wide North match: {n_dr1_matched:,} matched, {int(is_dr1_clean.sum()):,} DR1-clean stars "
        f"across {len(dr1_exps)} exposures; evaluating {n_eval_exp} held-out exposures ({len(eval_nights)} nights)",
        flush=True,
    )

    # Build strictly night-disjoint 40-CCD static template on all training nights
    keep_tpl = ~np.isin(exp_night[exp], eval_nights)
    u_norm_tpl = np.clip((x[keep_tpl] - 1.0) / 2048.0, 0.0, 1.0)
    v_norm_tpl = np.clip((y[keep_tpl] - 1.0) / 4612.0, 0.0, 1.0)
    mom_tpl = np.column_stack([T[keep_tpl], e1[keep_tpl] * T[keep_tpl], e2[keep_tpl] * T[keep_tpl]])
    t_tpl = time.time()
    night_disjoint_tpl = build_static_template_from_stars(
        exp[keep_tpl],
        ccd[keep_tpl],
        u_norm_tpl,
        v_norm_tpl,
        mom_tpl,
        snr=snr[keep_tpl],
        n_ccds=40,
        nx=8,
        ny=16,
        shrink_n0=20.0,
        t_mode="additive",
    )
    print(
        f"Built strictly night-disjoint 40-CCD static template on {int(keep_tpl.sum()):,} stars "
        f"in {time.time() - t_tpl:.1f}s",
        flush=True,
    )

    # Assemble held-out evaluation dataset with deterministic 70/30 per-(exp, ccd) train/test split
    # Test stars are restricted to DR1-confirmed clean isolated stars!
    in_eval = np.isin(exp, eval_exps)
    e_sub = exp[in_eval]
    c_sub = ccd[in_eval]
    x_sub = x[in_eval]
    y_sub = y[in_eval]
    ra_sub = ra[in_eval]
    dec_sub = dec[in_eval]
    snr_sub = snr[in_eval]
    T_sub, e1_sub, e2_sub = T[in_eval], e1[in_eval], e2[in_eval]
    dr1_sub = is_dr1_clean[in_eval]

    # Remap eval exposure ids to 0..n_eval_exp-1
    exp_map = {int(eid): i for i, eid in enumerate(eval_exps)}
    e_local = np.array([exp_map[int(eid)] for eid in e_sub], dtype=np.int64)
    u_sub, v_sub = _tangent_uv_arcmin(ra_sub, dec_sub, exp_ra0[e_sub], exp_dec0[e_sub])
    mom_sub = np.column_stack([T_sub, e1_sub * T_sub, e2_sub * T_sub])

    # Split within each (e_local, ccd): 30% of DR1-clean stars held out for test, rest for train
    is_test = np.zeros(len(e_local), dtype=bool)
    n_train_per_ec = np.zeros((n_eval_exp, 40), dtype=np.int64)
    for ei in range(n_eval_exp):
        for ci in range(40):
            m_ec = (e_local == ei) & (c_sub == ci)
            if not np.any(m_ec):
                continue
            idx_dr1 = np.flatnonzero(m_ec & dr1_sub)
            n_tot_ec = int(m_ec.sum())
            if len(idx_dr1) >= 2 and n_tot_ec >= 5:
                n_te = max(1, int(round(0.30 * len(idx_dr1))))
                # Ensure at least 3 training stars remain if possible
                n_te = min(n_te, max(1, n_tot_ec - 3))
                chosen = rng.choice(idx_dr1, size=n_te, replace=False)
                is_test[chosen] = True
            n_train_per_ec[ei, ci] = int(np.sum(m_ec & ~is_test))

    tr_m = ~is_test
    te_m = is_test
    print(f"Held-out split: {int(tr_m.sum()):,} train stars, {int(te_m.sum()):,} DR1-clean test stars", flush=True)

    # CCD centers in tangent-plane arcmin (from training stars)
    ccd_centers = np.zeros((40, 2), dtype=np.float64)
    for ci in range(40):
        mc = tr_m & (c_sub == ci)
        if np.any(mc):
            ccd_centers[ci] = [float(np.median(u_sub[mc])), float(np.median(v_sub[mc]))]

    train_dict = {
        "exp_idx": e_local[tr_m],
        "ccd": c_sub[tr_m].astype(np.int64),
        "u_arcmin": u_sub[tr_m],
        "v_arcmin": v_sub[tr_m],
        "x_px": x_sub[tr_m],
        "y_px": y_sub[tr_m],
        "snr": snr_sub[tr_m],
        "measured": mom_sub[tr_m],
        "ccd_centers_arcmin": ccd_centers,
        "ccd_shape_px": (2048, 4612),
    }
    test_dict = {
        "exp_idx": e_local[te_m],
        "ccd": c_sub[te_m].astype(np.int64),
        "u_arcmin": u_sub[te_m],
        "v_arcmin": v_sub[te_m],
        "x_px": x_sub[te_m],
        "y_px": y_sub[te_m],
        "snr": snr_sub[te_m],
        "ccd_centers_arcmin": ccd_centers,
        "ccd_shape_px": (2048, 4612),
    }

    # Build scoring.closure truth dict for held-out real stars
    wind_phi = exp_phi_wind[eval_exps]
    wind_vec = np.column_stack([np.cos(wind_phi), np.sin(wind_phi)])
    test_truth = {
        "exp_idx": test_dict["exp_idx"],
        "ccd": test_dict["ccd"],
        "u_arcmin": test_dict["u_arcmin"],
        "v_arcmin": test_dict["v_arcmin"],
        "snr": test_dict["snr"],
        "total": mom_sub[te_m],
        "measured": mom_sub[te_m],
        "wind_vec_uv": wind_vec,
        "ccd_centers_arcmin": ccd_centers,
    }
    edge_frac = np.minimum(
        np.minimum(x_sub[te_m] / 2048.0, 1.0 - x_sub[te_m] / 2048.0),
        np.minimum(y_sub[te_m] / 4612.0, 1.0 - y_sub[te_m] / 4612.0),
    )
    is_sparse_ccd = np.array(
        [n_train_per_ec[ei, ci] <= 15 for ei, ci in zip(test_dict["exp_idx"], test_dict["ccd"])],
        dtype=bool,
    )
    true_et = moments_to_et(mom_sub[te_m])

    estimators = {
        "psfex_deg3": lambda tr, te: fit_predict_poly_ccd(tr, te, degree=3),
        "psfex_tuned": lambda tr, te: fit_predict_psfex_tuned(tr, te),
        "static_res_deg1": lambda tr, te: fit_predict_static_res_deg1(tr, te, template=night_disjoint_tpl),
        "static_res_rbf_fp": lambda tr, te: fit_predict_static_res_rbf_fp(tr, te, template=night_disjoint_tpl),
        "fp6_gp8": lambda tr, te: fit_predict_fp6_gp8(tr, te, maxiter=30, n_hyper=250, seed=0),
        "static_res_gp8": lambda tr, te: fit_predict_static_res_gp8(
            tr, te, template=night_disjoint_tpl, maxiter=30, n_hyper=250, seed=0
        ),
        "static_res_gp8_warm": lambda tr, te: fit_predict_static_res_gp8_warm(
            tr, te, template=night_disjoint_tpl, maxiter=30, maxiter_warm=8, n_hyper=250, seed=0
        ),
        "static_res_gp8_eb": lambda tr, te: fit_predict_static_res_gp8_eb(
            tr, te, template=night_disjoint_tpl, maxiter=30, n_hyper=250, n_calib_exps=3, seed=0
        ),
        "static_res_gp8_warm_cal": lambda tr, te: fit_predict_static_res_gp8_warm(
            tr,
            te,
            template=night_disjoint_tpl,
            maxiter=30,
            maxiter_warm=8,
            n_hyper=250,
            sky_floor_nugget=True,
            clip_sigma=3.5,
            seed=0,
        ),
        "static_res_gp8_eb_cal": lambda tr, te: fit_predict_static_res_gp8_eb(
            tr,
            te,
            template=night_disjoint_tpl,
            maxiter=30,
            n_hyper=250,
            n_calib_exps=3,
            sky_floor_nugget=True,
            clip_sigma=3.5,
            seed=0,
        ),
    }

    out: dict[str, Any] = {
        "meta": {
            "n_total_unions_exposures": int(len(exp_night)),
            "n_total_clean_stars": int(len(exp)),
            "n_template_train_stars": int(np.sum(keep_tpl)),
            "n_eval_exposures": int(n_eval_exp),
            "n_eval_nights": int(len(eval_nights)),
            "n_train_stars_eval": int(np.sum(tr_m)),
            "n_test_stars_dr1_clean": int(np.sum(te_m)),
            "n_sparse_test_stars": int(np.sum(is_sparse_ccd)),
            "dr1_matched_total": int(n_dr1_matched),
        },
        "estimators": {},
    }

    for name, fn in estimators.items():
        t_e = time.time()
        pred = np.asarray(fn(train_dict, test_dict), dtype=np.float64)
        rep = closure(test_truth, pred, r_gal=0.75, alpha_psf=0.03)
        mod_et = moments_to_et(pred)
        summary = _summarize_closure(rep, true_et, mod_et, edge_frac, is_sparse_ccd)
        summary["runtime_s"] = float(time.time() - t_e)
        out["estimators"][name] = summary
        print(
            f"[{name:17s}] ({summary['runtime_s']:5.1f}s) "
            f"rms_e={summary['rms_e']:.5f} (sparse={summary['rms_e_sparse_ccd']:.5f}, "
            f"edge/int={summary['edge_to_interior_ratio']:.3f}) "
            f"dT/T={summary['rms_dT_over_T']:.5f} "
            f"dxi+={summary['delta_xi_plus_1_10_arcmin']:.3e}",
            flush=True,
        )

    out["meta"]["elapsed_s"] = float(time.time() - t0)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON} in {out['meta']['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
