"""Validate `narcissus.images.psf` against real UNIONS stars and real MegaCam exposures on Nibi.

Runs four real-data checks and writes a JSON summary to `validation/results/psf_real_unions_validation.json`:
1. `FocalPlaneLayout` + `fp6` hierarchical moment correction on 200 real UNIONS exposures
   from `stars_flat.npz` (held-out exposure prior + 50/50 held-out star split).
2. `gp8` S/N-weighted atmospheric GP interpolation on 20 real UNIONS exposures
   (50/50 held-out star split, comparing against ShapePipe PSFEx).
3. `fit_piff_ccd` + `PiffPsfField` vs ShapePipe `PsfExModel` + `star_residuals.measure_ccd`
   on real MegaCam exposure `2086786` (`R1_TRAIN` -> `R1_RESERVE` stars across 8 CCDs).
4. `PhysicalPsfField` driven by real CADC headers + Maunakea DIMM/MASS seeing metadata
   compared against measured real MegaCam star PSF sizes and ellipticities.
"""

from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import galsim
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.contracts import PsfField, StampOrigin
from narcissus.images.psf import (
    AtmosphereConfig,
    Gp8Model,
    MomentPsfField,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    PiffPsfField,
    PsfExModel,
    SiteConfig,
    fine_cell_index,
    fit_focal_plane_layout,
    fit_fp6_exposure,
    fit_gp8_hyperparams,
    fit_piff_ccd,
    learn_fp6_prior,
    predict_fp6_moments,
    predict_gp8,
)
from narcissus.images.psf.star_residuals import measure_ccd
from narcissus.survey.surveys.site_metadata import (
    load_cadc_headers,
    load_cadc_tap_metadata,
    load_maunakea_seeing,
)

STARS_FLAT = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_DIR = Path("/project/6001537/cmurray/shared_narcissus_data/megacam_fp_psf/meta")
EXP_2086786_TAR = Path("/scratch/cmurray/starsel/pkg/2086786.tar")
EXP_2086786_SCI = Path("/project/6001537/unions-wl/exposures/2086786p.fits.fz")
EXP_2086786_FLAG = Path("/project/6001537/unions-wl/exposures/2086786p.flag.fits.fz")
OUT_JSON = Path(__file__).resolve().parent / "results" / "psf_real_unions_validation.json"


def _hsm_moments(img: np.ndarray, pixel_scale: float) -> tuple[float, float, float] | None:
    im = galsim.Image(np.ascontiguousarray(img, dtype=np.float64), scale=float(pixel_scale))
    r = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if r.moments_status != 0:
        return None
    t_arcsec2 = 2.0 * (r.moments_sigma * float(pixel_scale)) ** 2
    return float(r.observed_shape.g1), float(r.observed_shape.g2), float(t_arcsec2)


def validate_focal_plane_and_fp6() -> tuple[dict, dict]:
    """Validate FocalPlaneLayout and fp6 on 200 real UNIONS exposures."""
    t0 = time.time()
    z = np.load(STARS_FLAT)
    exp_all = z["exp"].astype(np.int64)
    # Pick 200 well-populated exposures (>= 500 stars each) spread across the survey.
    counts = np.bincount(exp_all)
    rich_exps = np.flatnonzero(counts >= 500)
    rng = np.random.default_rng(42)
    chosen_exps = np.sort(rng.choice(rich_exps, size=200, replace=False))
    sel = np.isin(exp_all, chosen_exps)

    exp_raw = exp_all[sel]
    _, exp_idx = np.unique(exp_raw, return_inverse=True)
    ccd = z["ccd"][sel].astype(np.int64)
    x = z["x"][sel].astype(np.float64)
    y = z["y"][sel].astype(np.float64)
    ra = z["ra"][sel].astype(np.float64)
    dec = z["dec"][sel].astype(np.float64)
    q1 = z["q1"][sel].astype(np.float64)
    q2 = z["q2"][sel].astype(np.float64)
    dT = z["dT"][sel].astype(np.float64)
    p1 = z["p1"][sel].astype(np.float64)
    p2 = z["p2"][sel].astype(np.float64)
    Tp = z["Tp"][sel].astype(np.float64)
    snr = z["snr"][sel].astype(np.float64)
    mag = z["mag"][sel].astype(np.float64)
    names = z["names"]

    sT = Tp / (1.0 - dT)
    ms = np.column_stack([sT, (q1 + p1) * sT, (q2 + p2) * sT])
    mm = np.column_stack([Tp, p1 * Tp, p2 * Tp])
    good = (
        np.isfinite(ms).all(axis=1)
        & np.isfinite(mm).all(axis=1)
        & (np.abs(dT) < 0.5)
        & (np.abs(q1) < 0.2)
        & (np.abs(q2) < 0.2)
        & (ccd >= 0)
        & (ccd < 40)
        & (Tp > 0.05)
        & (sT > 0.05)
    )

    exp_idx = exp_idx[good]
    exp_raw = exp_raw[good]
    ccd = ccd[good]
    x, y = x[good], y[good]
    ra, dec = ra[good], dec[good]
    ms, mm = ms[good], mm[good]
    snr, mag = snr[good], mag[good]

    # 1. FocalPlaneLayout fit and tangent-plane residual check.
    layout, ra0_deg, dec0_deg = fit_focal_plane_layout(exp_idx, ccd, x, y, ra, dec, n_ccd=40, n_iter=5)
    uv = layout.pixel_to_uv(ccd, x, y)
    r0 = np.deg2rad(ra0_deg[exp_idx])
    d0 = np.deg2rad(dec0_deg[exp_idx])
    rr, dd = np.deg2rad(ra), np.deg2rad(dec)
    cos_c = np.sin(dd) * np.sin(d0) + np.cos(dd) * np.cos(d0) * np.cos(rr - r0)
    xi_arcmin = np.rad2deg(np.cos(dd) * np.sin(rr - r0) / cos_c) * 60.0
    eta_arcmin = np.rad2deg((np.sin(dd) * np.cos(d0) - np.cos(dd) * np.sin(d0) * np.cos(rr - r0)) / cos_c) * 60.0
    pos_resid_arcsec = np.hypot(uv[:, 0] - xi_arcmin, uv[:, 1] - eta_arcmin) * 60.0

    # 2. fp6: train prior on first 100 exposures, evaluate on last 100 exposures (50/50 star split).
    fc = fine_cell_index(ccd, x, y)
    train_exp_mask = exp_idx < 100
    prior = learn_fp6_prior(
        exp_idx[train_exp_mask],
        ms[train_exp_mask],
        mm[train_exp_mask],
        fc[train_exp_mask],
        ccd[train_exp_mask],
        n_fine=40 * 32,
        n_ccd=40,
        seed=7,
    )

    # Evaluate on held-out 100 exposures with 50/50 within-exposure star split.
    eval_star_t, eval_star_e1, eval_star_e2 = [], [], []
    psfex_t, psfex_e1, psfex_e2 = [], [], []
    fp6_s_t, fp6_s_e1, fp6_s_e2 = [], [], []
    fp6_g_t, fp6_g_e1, fp6_g_e2 = [], [], []
    eval_fc = []

    for e in range(100, 200):
        m = exp_idx == e
        idx = np.flatnonzero(m)
        if idx.size < 40:
            continue
        perm = rng.permutation(idx)
        mid = len(perm) // 2
        tr, te = perm[:mid], perm[mid:]

        fit_s = fit_fp6_exposure(ms[tr], mm[tr], prior, parts=("S", "c", "scale"), fine_cell=fc[tr], ccd=ccd[tr])
        pred_s = predict_fp6_moments(fit_s, mm[te], fine_cell=fc[te], ccd=ccd[te])

        fit_g = fit_fp6_exposure(ms[tr], mm[tr], prior, parts=("S", "c", "scale", "g"), fine_cell=fc[tr], ccd=ccd[tr])
        pred_g = predict_fp6_moments(fit_g, mm[te], fine_cell=fc[te], ccd=ccd[te])

        eval_star_t.append(ms[te, 0])
        eval_star_e1.append(ms[te, 1] / ms[te, 0])
        eval_star_e2.append(ms[te, 2] / ms[te, 0])
        psfex_t.append(mm[te, 0])
        psfex_e1.append(mm[te, 1] / mm[te, 0])
        psfex_e2.append(mm[te, 2] / mm[te, 0])
        fp6_s_t.append(pred_s[:, 0])
        fp6_s_e1.append(pred_s[:, 1] / pred_s[:, 0])
        fp6_s_e2.append(pred_s[:, 2] / pred_s[:, 0])
        fp6_g_t.append(pred_g[:, 0])
        fp6_g_e1.append(pred_g[:, 1] / pred_g[:, 0])
        fp6_g_e2.append(pred_g[:, 2] / pred_g[:, 0])
        eval_fc.append(fc[te])

    st = np.concatenate(eval_star_t)
    se1, se2 = np.concatenate(eval_star_e1), np.concatenate(eval_star_e2)
    fc_te = np.concatenate(eval_fc)

    def _metrics(mt: np.ndarray, me1: np.ndarray, me2: np.ndarray) -> dict:
        dt_rel = (st - mt) / st
        de1 = se1 - me1
        de2 = se2 - me2
        # Spatial cell-to-cell RMS across fine cells with >= 20 held-out stars.
        cell_dt, cell_e1, cell_e2 = [], [], []
        for c in np.unique(fc_te):
            cm = fc_te == c
            if cm.sum() >= 20:
                cell_dt.append(float(np.mean(dt_rel[cm])))
                cell_e1.append(float(np.mean(de1[cm])))
                cell_e2.append(float(np.mean(de2[cm])))
        return {
            "n_stars": int(len(st)),
            "mean_dT_over_T": float(np.mean(dt_rel)),
            "rms_dT_over_T": float(np.sqrt(np.mean(dt_rel**2))),
            "mean_de1": float(np.mean(de1)),
            "mean_de2": float(np.mean(de2)),
            "rms_de1": float(np.sqrt(np.mean(de1**2))),
            "rms_de2": float(np.sqrt(np.mean(de2**2))),
            "cell_rms_dT_over_T": float(np.std(cell_dt)),
            "cell_rms_de1": float(np.std(cell_e1)),
            "cell_rms_de2": float(np.std(cell_e2)),
            "n_cells": len(cell_dt),
        }

    # Check MomentPsfField protocol on a real fp6 prediction.
    mfield = MomentPsfField(
        predictor=lambda ra_, dec_, **kw: (float(fp6_g_e1[0][0]), float(fp6_g_e2[0][0]), float(fp6_g_t[0][0])),
        pixel_scale=0.187,
        stamp_size=33,
    )
    assert isinstance(mfield, PsfField)
    stamp = mfield.eval(float(ra[0]), float(dec[0]), exp_id=0, ccd_id=0, band="cfis_megacam_r")
    assert stamp.stamp_origin is StampOrigin.TRUE_CENTER
    assert np.isclose(stamp.image.sum(), 1.0, atol=1e-12)

    fp6_res = {
        "n_exposures_total": 200,
        "n_stars_total": int(len(exp_idx)),
        "layout_pos_resid_median_arcsec": float(np.median(pos_resid_arcsec)),
        "layout_pos_resid_p95_arcsec": float(np.percentile(pos_resid_arcsec, 95)),
        "psfex_raw": _metrics(np.concatenate(psfex_t), np.concatenate(psfex_e1), np.concatenate(psfex_e2)),
        "fp6_S_c_scale": _metrics(np.concatenate(fp6_s_t), np.concatenate(fp6_s_e1), np.concatenate(fp6_s_e2)),
        "fp6_S_c_scale_g": _metrics(np.concatenate(fp6_g_t), np.concatenate(fp6_g_e1), np.concatenate(fp6_g_e2)),
        "elapsed_s": float(time.time() - t0),
    }
    cache = {
        "exp_idx": exp_idx,
        "exp_raw": exp_raw,
        "names": names,
        "ccd": ccd,
        "uv": uv,
        "ms": ms,
        "mm": mm,
        "snr": snr,
        "mag": mag,
        "layout": layout,
    }
    return fp6_res, cache


def validate_gp8(cache: dict) -> dict:
    """Validate gp8 on 20 real UNIONS exposures (50/50 held-out star split)."""
    t0 = time.time()
    rng = np.random.default_rng(101)
    exp_idx = cache["exp_idx"]
    ccd = cache["ccd"]
    uv = cache["uv"]
    ms = cache["ms"]
    mm = cache["mm"]
    snr = cache["snr"]
    mag = cache["mag"]
    centers = cache["layout"].ccd_centers_arcmin

    # Test gp8 as a residual corrector on top of PSFEx AND directly on star moments.
    all_de1_raw, all_de2_raw, all_dt_raw = [], [], []
    all_de1_gp_res, all_de2_gp_res, all_dt_gp_res = [], [], []
    all_de1_gp_dir, all_de2_gp_dir, all_dt_gp_dir = [], [], []
    l_e_list, l_t_list = [], []

    for e in range(100, 120):
        m = (exp_idx == e) & np.isfinite(snr) & (snr > 10.0) & np.isfinite(mag)
        idx = np.flatnonzero(m)
        if idx.size < 200:
            continue
        perm = rng.permutation(idx)
        mid = len(perm) // 2
        tr, te = perm[:mid], perm[mid:]

        se1 = ms[:, 1] / ms[:, 0]
        se2 = ms[:, 2] / ms[:, 0]
        sT = ms[:, 0]
        me1 = mm[:, 1] / mm[:, 0]
        me2 = mm[:, 2] / mm[:, 0]
        mT = mm[:, 0]

        # 1) Direct gp8 on raw star moments (replacing PSFEx completely).
        t_med = float(np.median(sT[tr]))
        y_dir = np.column_stack([se1[tr], se2[tr], sT[tr] / t_med - 1.0])
        mean_dir = y_dir.mean(axis=0)
        y_dir_c = y_dir - mean_dir

        # Subsample up to 250 stars for hyperparameter optimization so L-BFGS-B stays fast.
        sub = rng.choice(len(tr), size=min(250, len(tr)), replace=False)
        pe_dir = fit_gp8_hyperparams(
            uv[tr[sub]], ccd[tr[sub]], y_dir_c[sub, :2], snr[tr[sub]], ccd_centers=centers, field="e", maxiter=40, min_length=1.0
        )
        pt_dir = fit_gp8_hyperparams(
            uv[tr[sub]], ccd[tr[sub]], y_dir_c[sub, 2], snr[tr[sub]], ccd_centers=centers, field="t", maxiter=40, min_length=1.0
        )
        q_raw = 1.0 / np.maximum(snr[tr], 1.0) ** 2
        q_norm = q_raw / max(float(np.median(q_raw)), 1e-30)

        model_dir = Gp8Model(
            uv_train=uv[tr],
            ccd_train=ccd[tr],
            fine_train=None,
            q_train=q_norm,
            residuals_train=y_dir_c,
            mean_offset=mean_dir,
            t_median=t_med,
            ccd_centers=centers,
            params_e=pe_dir,
            params_t=pt_dir,
        )
        pred_dir = predict_gp8(model_dir, uv[te], ccd[te])

        # 2) Residual gp8 on (star - PSFEx).
        res_e1 = se1[tr] - me1[tr]
        res_e2 = se2[tr] - me2[tr]
        res_dt = (sT[tr] - mT[tr]) / mT[tr]
        y_res = np.column_stack([res_e1, res_e2, res_dt])
        mean_res = y_res.mean(axis=0)
        y_res_c = y_res - mean_res
        pe_res = fit_gp8_hyperparams(
            uv[tr[sub]], ccd[tr[sub]], y_res_c[sub, :2], snr[tr[sub]], ccd_centers=centers, field="e", maxiter=40, min_length=1.0
        )
        pt_res = fit_gp8_hyperparams(
            uv[tr[sub]], ccd[tr[sub]], y_res_c[sub, 2], snr[tr[sub]], ccd_centers=centers, field="t", maxiter=40, min_length=1.0
        )
        model_res = Gp8Model(
            uv_train=uv[tr],
            ccd_train=ccd[tr],
            fine_train=None,
            q_train=q_norm,
            residuals_train=y_res_c,
            mean_offset=mean_res,
            t_median=1.0,
            ccd_centers=centers,
            params_e=pe_res,
            params_t=pt_res,
        )
        pred_res = predict_gp8(model_res, uv[te], ccd[te])
        # predict_gp8 returns t_out = (total[:, 2] + 1) * t_median -> subtract 1.0 for fractional dT/T
        corr_e1 = me1[te] + pred_res[:, 0]
        corr_e2 = me2[te] + pred_res[:, 1]
        corr_T = mT[te] * pred_res[:, 2]

        l_e_list.append(pe_dir.l_spatial)
        l_t_list.append(pt_dir.l_spatial)

        all_de1_raw.append(se1[te] - me1[te])
        all_de2_raw.append(se2[te] - me2[te])
        all_dt_raw.append((sT[te] - mT[te]) / sT[te])

        all_de1_gp_dir.append(se1[te] - pred_dir[:, 0])
        all_de2_gp_dir.append(se2[te] - pred_dir[:, 1])
        all_dt_gp_dir.append((sT[te] - pred_dir[:, 2]) / sT[te])

        all_de1_gp_res.append(se1[te] - corr_e1)
        all_de2_gp_res.append(se2[te] - corr_e2)
        all_dt_gp_res.append((sT[te] - corr_T) / sT[te])

    def _summ(de1, de2, dt):
        a1, a2, at = np.concatenate(de1), np.concatenate(de2), np.concatenate(dt)
        return {
            "n_stars": int(len(a1)),
            "mean_dT_over_T": float(np.mean(at)),
            "rms_dT_over_T": float(np.sqrt(np.mean(at**2))),
            "mean_de1": float(np.mean(a1)),
            "mean_de2": float(np.mean(a2)),
            "rms_de1": float(np.sqrt(np.mean(a1**2))),
            "rms_de2": float(np.sqrt(np.mean(a2**2))),
        }

    return {
        "n_exposures": len(l_e_list),
        "median_l_spatial_e_arcmin": float(np.median(l_e_list)),
        "median_l_spatial_t_arcmin": float(np.median(l_t_list)),
        "psfex_raw": _summ(all_de1_raw, all_de2_raw, all_dt_raw),
        "gp8_direct": _summ(all_de1_gp_dir, all_de2_gp_dir, all_dt_gp_dir),
        "gp8_on_psfex_resid": _summ(all_de1_gp_res, all_de2_gp_res, all_dt_gp_res),
        "elapsed_s": float(time.time() - t0),
    }


def validate_piff_vs_psfex_real_exposure() -> dict:
    """Fit Piff via fit_piff_ccd on real exposure 2086786 R1_TRAIN stars and compare vs PSFEx on R1_RESERVE."""
    t0 = time.time()
    ccds = [0, 4, 12, 13, 21, 22, 31, 35]
    stamp_size = 33
    half = stamp_size // 2
    pixel_scale = 0.187

    with tarfile.open(EXP_2086786_TAR) as tf:
        cat_bytes = tf.extractfile("2086786/cat.fits").read()
        with fits.open(io.BytesIO(cat_bytes)) as chdul:
            cat = chdul[1].data.copy()
        psfex_models: dict[int, PsfExModel] = {}
        for c in ccds:
            pbytes = tf.extractfile(f"2086786/psf/star_split_ratio_80-2086786-{c}.psf").read()
            with fits.open(io.BytesIO(pbytes)) as phdul:
                psfex_models[c] = PsfExModel.from_hdul(phdul)

    piff_de1, piff_de2, piff_dt = [], [], []
    psfex_de1, psfex_de2, psfex_dt = [], [], []
    mod_piff_g1, mod_psfex_g1 = [], []
    mod_piff_T, mod_psfex_T = [], []
    n_train_tot, n_res_tot = 0, 0
    per_ccd = []

    with fits.open(EXP_2086786_SCI) as hsci, fits.open(EXP_2086786_FLAG) as hflg:
        for c in ccds:
            # MegaCam .fits.fz HDUs are 1-indexed (HDU c+1 corresponds to CCD c).
            sci = hsci[c + 1].data.astype(np.float64)
            flg = hflg[c + 1].data
            wcs = WCS(hsci[c + 1].header)
            # Robust sky background & RMS estimate from unflagged pixels.
            unflagged = sci[flg == 0]
            sky_med = float(np.median(unflagged))
            sky_rms = float(1.4826 * np.median(np.abs(unflagged - sky_med)))
            sci_sub = sci - sky_med
            ny, nx = sci_sub.shape

            m_tr = (cat["CCD"] == c) & (cat["R1_TRAIN"].astype(bool))
            m_re = (cat["CCD"] == c) & (cat["R1_RESERVE"].astype(bool))
            tr_ra, tr_dec = cat["XWIN_WORLD"][m_tr].astype(float), cat["YWIN_WORLD"][m_tr].astype(float)
            re_ra, re_dec = cat["XWIN_WORLD"][m_re].astype(float), cat["YWIN_WORLD"][m_re].astype(float)

            # Extract clean training stamps for fit_piff_ccd.
            x0, y0 = wcs.all_world2pix(tr_ra, tr_dec, 0)
            stamps_tr, vars_tr, u_tr, v_tr = [], [], [], []
            for xi, yi in zip(x0, y0):
                ix, iy = int(np.rint(xi)), int(np.rint(yi))
                if ix < half or ix >= nx - half or iy < half or iy >= ny - half:
                    continue
                cut = sci_sub[iy - half : iy + half + 1, ix - half : ix + half + 1]
                bad = flg[iy - half : iy + half + 1, ix - half : ix + half + 1] != 0
                if cut.max() >= 30000.0 or bad[half - 3 : half + 4, half - 3 : half + 4].any():
                    continue
                if cut.sum() <= 0:
                    continue
                stamps_tr.append(cut)
                vars_tr.append(sky_rms**2)
                u_tr.append(xi * pixel_scale)
                v_tr.append(yi * pixel_scale)

            if len(stamps_tr) < 15:
                continue
            piff_psf, (uc, vc) = fit_piff_ccd(
                np.asarray(stamps_tr),
                np.asarray(vars_tr),
                np.asarray(u_tr),
                np.asarray(v_tr),
                pixel_scale=pixel_scale,
                model_scale=pixel_scale,
                model_size=25,
                poly_order=2,
                max_iter=10,
            )
            n_train_tot += len(stamps_tr)

            # Wrap in PiffPsfField and verify PsfField protocol.
            def _w2p(ra_, dec_, _e, _c, _b, _wcs=wcs, _uc=uc, _vc=vc):
                px, py = _wcs.all_world2pix(ra_, dec_, 0)
                return (float(px) * pixel_scale - _uc) / pixel_scale, (float(py) * pixel_scale - _vc) / pixel_scale

            piff_field = PiffPsfField(
                models={(2086786, c, "cfis_megacam_r"): piff_psf},
                world_to_pixel=_w2p,
                pixel_scale=pixel_scale,
                stamp_size=stamp_size,
            )
            assert isinstance(piff_field, PsfField)

            def _piff_model_stamps(x1_arr, y1_arr, _piff=piff_psf, _uc=uc, _vc=vc):
                out = []
                for x1, y1 in zip(x1_arr, y1_arr):
                    lx = ((x1 - 1.0) * pixel_scale - _uc) / pixel_scale
                    ly = ((y1 - 1.0) * pixel_scale - _vc) / pixel_scale
                    arr = np.asarray(_piff.draw(lx, ly, chipnum=0, stamp_size=stamp_size).array, dtype=np.float64)
                    out.append(arr / arr.sum())
                return np.stack(out)

            # Evaluate both Piff and PSFEx on held-out R1_RESERVE stars via measure_ccd.
            res_psfex = measure_ccd(
                sci_sub,
                flg,
                wcs,
                re_ra,
                re_dec,
                lambda x1, y1, _m=psfex_models[c]: _m.evaluate(x1 - 1.0, y1 - 1.0, resample_to_native=True),
                noise_rms=sky_rms,
                stamp=stamp_size,
            )
            res_piff = measure_ccd(
                sci_sub,
                flg,
                wcs,
                re_ra,
                re_dec,
                _piff_model_stamps,
                noise_rms=sky_rms,
                stamp=stamp_size,
            )
            if not res_psfex or not res_piff:
                continue
            # Match by common star index.
            common, i_px, i_pf = np.intersect1d(res_psfex["index"], res_piff["index"], return_indices=True)
            if common.size == 0:
                continue
            n_res_tot += int(common.size)

            px_de1 = res_psfex["g1_star"][i_px] - res_psfex["g1_model"][i_px]
            px_de2 = res_psfex["g2_star"][i_px] - res_psfex["g2_model"][i_px]
            px_dt = (res_psfex["T_star"][i_px] - res_psfex["T_model"][i_px]) / res_psfex["T_star"][i_px]

            pf_de1 = res_piff["g1_star"][i_pf] - res_piff["g1_model"][i_pf]
            pf_de2 = res_piff["g2_star"][i_pf] - res_piff["g2_model"][i_pf]
            pf_dt = (res_piff["T_star"][i_pf] - res_piff["T_model"][i_pf]) / res_piff["T_star"][i_pf]

            psfex_de1.append(px_de1)
            psfex_de2.append(px_de2)
            psfex_dt.append(px_dt)
            piff_de1.append(pf_de1)
            piff_de2.append(pf_de2)
            piff_dt.append(pf_dt)
            mod_psfex_g1.append(res_psfex["g1_model"][i_px])
            mod_piff_g1.append(res_piff["g1_model"][i_pf])
            mod_psfex_T.append(res_psfex["T_model"][i_px])
            mod_piff_T.append(res_piff["T_model"][i_pf])
            per_ccd.append(
                {
                    "ccd": c,
                    "n_train": len(stamps_tr),
                    "n_reserve": int(common.size),
                    "psfex_mean_dT_over_T": float(np.mean(px_dt)),
                    "piff_mean_dT_over_T": float(np.mean(pf_dt)),
                    "psfex_rms_de1": float(np.sqrt(np.mean(px_de1**2))),
                    "piff_rms_de1": float(np.sqrt(np.mean(pf_de1**2))),
                }
            )

    px1, px2, pxt = np.concatenate(psfex_de1), np.concatenate(psfex_de2), np.concatenate(psfex_dt)
    pf1, pf2, pft = np.concatenate(piff_de1), np.concatenate(piff_de2), np.concatenate(piff_dt)
    mg1_px, mg1_pf = np.concatenate(mod_psfex_g1), np.concatenate(mod_piff_g1)
    mT_px, mT_pf = np.concatenate(mod_psfex_T), np.concatenate(mod_piff_T)

    return {
        "exp_id": 2086786,
        "ccds_tested": ccds,
        "n_train_stars": n_train_tot,
        "n_reserve_stars": n_res_tot,
        "psfex_reserve": {
            "mean_dT_over_T": float(np.mean(pxt)),
            "rms_dT_over_T": float(np.sqrt(np.mean(pxt**2))),
            "mean_de1": float(np.mean(px1)),
            "mean_de2": float(np.mean(px2)),
            "rms_de1": float(np.sqrt(np.mean(px1**2))),
            "rms_de2": float(np.sqrt(np.mean(px2**2))),
        },
        "piff_reserve": {
            "mean_dT_over_T": float(np.mean(pft)),
            "rms_dT_over_T": float(np.sqrt(np.mean(pft**2))),
            "mean_de1": float(np.mean(pf1)),
            "mean_de2": float(np.mean(pf2)),
            "rms_de1": float(np.sqrt(np.mean(pf1**2))),
            "rms_de2": float(np.sqrt(np.mean(pf2**2))),
        },
        "model_parity_piff_vs_psfex": {
            "corr_g1": float(np.corrcoef(mg1_px, mg1_pf)[0, 1]),
            "corr_T": float(np.corrcoef(mT_px, mT_pf)[0, 1]),
            "median_rel_T_diff": float(np.median((mT_pf - mT_px) / mT_px)),
        },
        "per_ccd": per_ccd,
        "elapsed_s": float(time.time() - t0),
    }


def validate_physical_psf_with_real_site_metadata() -> dict:
    """Drive PhysicalPsfField from real CADC + Maunakea DIMM/MASS metadata and compare to real stars."""
    t0 = time.time()
    hdrs = load_cadc_headers(META_DIR / "cadc_headers.csv")
    tap = load_cadc_tap_metadata(META_DIR / "cadc_meta.csv")
    mk = load_maunakea_seeing(META_DIR / "mkwc.npz")

    z = np.load(STARS_FLAT)
    exp_all = z["exp"].astype(np.int64)
    names = z["names"]
    Tp_all = z["Tp"]
    dT_all = z["dT"]
    p1_all = z["p1"]
    p2_all = z["p2"]
    q1_all = z["q1"]
    q2_all = z["q2"]

    # Map exposure ID -> index in stars_flat.
    name_to_idx: dict[int, int] = {}
    for i, nm in enumerate(names):
        s = str(nm)
        digits = "".join(ch for ch in s if ch.isdigit())
        if digits:
            name_to_idx[int(digits)] = i

    # Vectorized lookup of DIMM and MASS seeing for all CADC exposures.
    hdr_exps = np.asarray(hdrs["exp_id"], dtype=np.int64)
    hdr_mjd = np.asarray(hdrs["MJD-OBS"], dtype=np.float64)
    hdr_am = np.asarray(hdrs["AIRMASS"], dtype=np.float64)
    hdr_et = np.asarray(hdrs["EXPTIME"], dtype=np.float64)
    dimm_all, mass_all = mk.seeing_at(hdr_mjd)

    ra_all = z["ra"]
    dec_all = z["dec"]
    comparisons = []
    valid_idx = np.flatnonzero(
        np.isfinite(dimm_all)
        & np.isfinite(mass_all)
        & np.isfinite(hdr_am)
        & (hdr_am >= 1.0)
        & (dimm_all > 0.35)
        & (dimm_all < 1.2)
        & (mass_all > 0.1)
        & (mass_all < dimm_all)
    )
    for vi in valid_idx:
        if len(comparisons) >= 5:
            break
        exp_id = int(hdr_exps[vi])
        if exp_id not in name_to_idx:
            continue
        airmass = float(hdr_am[vi])
        exptime = float(hdr_et[vi]) if np.isfinite(hdr_et[vi]) else 60.0
        dimm = float(dimm_all[vi])
        mass = float(mass_all[vi])

        eidx = name_to_idx[exp_id]
        sel = (exp_all == eidx) & np.isfinite(Tp_all) & np.isfinite(dT_all) & (np.abs(dT_all) < 0.3)
        if sel.sum() < 200:
            continue
        ra0 = float(np.median(ra_all[sel]))
        dec0 = float(np.median(dec_all[sel]))
        real_T = Tp_all[sel] / (1.0 - dT_all[sel])
        real_e1 = p1_all[sel] + q1_all[sel]
        real_e2 = p2_all[sel] + q2_all[sel]

        cfg = PhysicalPsfConfig(
            ra0_deg=float(ra0),
            dec0_deg=float(dec0),
            site=SiteConfig(),
            atmosphere=AtmosphereConfig(
                airmass=float(airmass),
                dimm_seeing_arcsec=float(dimm),
                mass_seeing_arcsec=float(mass),
                exptime_s=float(min(max(exptime, 10.0), 120.0)),
            ),
            optics=OpticsConfig(night_state=(0.0, 0.0, 0.0)),
            n_photons=100_000,
            stamp_size=33,
            seed=int(exp_id % 10000),
        )
        field = PhysicalPsfField(cfg)
        sim_T, sim_e_abs = [], []
        offsets = [(0.0, 0.0), (0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2)]
        for k, (dra, ddec) in enumerate(offsets):
            st = field.eval(
                float(ra0) + dra,
                float(dec0) + ddec,
                exp_id=int(exp_id),
                ccd_id=k,
                band="cfis_megacam_r",
                color=1.0,
            )
            mom = _hsm_moments(st.image, st.pixel_scale)
            if mom is not None:
                sim_T.append(mom[2])
                sim_e_abs.append(float(np.hypot(mom[0], mom[1])))

        comparisons.append(
            {
                "exp_id": int(exp_id),
                "airmass": float(airmass),
                "dimm_arcsec": float(dimm),
                "mass_arcsec": float(mass),
                "n_real_stars": int(sel.sum()),
                "real_median_T_arcsec2": float(np.median(real_T)),
                "sim_median_T_arcsec2": float(np.median(sim_T)),
                "T_ratio_sim_over_real": float(np.median(sim_T) / np.median(real_T)),
                "real_median_abs_e": float(np.median(np.hypot(real_e1, real_e2))),
                "sim_median_abs_e": float(np.median(sim_e_abs)),
            }
        )

    ratios = [c["T_ratio_sim_over_real"] for c in comparisons]
    return {
        "n_exposures": len(comparisons),
        "median_T_ratio_sim_over_real": float(np.median(ratios)) if ratios else float("nan"),
        "exposures": comparisons,
        "elapsed_s": float(time.time() - t0),
    }


def main() -> None:
    import sys

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    only_phys = "--only-physical" in sys.argv
    if only_phys and OUT_JSON.exists():
        results: dict = json.loads(OUT_JSON.read_text())
    else:
        results = {}
        print("=== 1/4: FocalPlaneLayout + fp6 on real UNIONS stars_flat.npz ===")
        fp6_res, cache = validate_focal_plane_and_fp6()
        results["focal_plane_and_fp6"] = fp6_res
        print(json.dumps(fp6_res, indent=2))

        print("\n=== 2/4: gp8 on real UNIONS stars_flat.npz ===")
        gp8_res = validate_gp8(cache)
        results["gp8"] = gp8_res
        print(json.dumps(gp8_res, indent=2))

        print("\n=== 3/4: PiffPsfField vs PsfExModel on real exposure 2086786 ===")
        piff_res = validate_piff_vs_psfex_real_exposure()
        results["piff_vs_psfex_2086786"] = piff_res
        print(json.dumps(piff_res, indent=2))

    print("\n=== 4/4: PhysicalPsfField driven by real CADC + MKAM site metadata ===")
    phys_res = validate_physical_psf_with_real_site_metadata()
    results["physical_psf_real_meta"] = phys_res
    print(json.dumps(phys_res, indent=2))

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
