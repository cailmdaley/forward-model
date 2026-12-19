#!/usr/bin/env python3
"""Curiosity Delta Burst 15 — Stage 1: Real UNIONS MegaCam Coadd Weight-Map `N_exp`
Boundary Geometry, Coadd PSF-Star Residual Forensics, Euclid DR1 Star-Purity Check,
and Real-Tile Edge-Stamp Harvest.

HARD BLINDING WALL:
  Strictly coadd weight maps, PSF stars (`stars.hdf5` ACCEPTED==1 + coadd star HSM
  moments), and source-free real-sky background stamps ONLY.
  ZERO real UNIONS galaxy shear (`e1`, `e2`) is ever loaded, computed, or logged.
  Strictly Euclid DR1 MER/VIS (`north_h225`, ZERO Q1) for star purity verification.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import galsim
import h5py
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from narcissus.images.psf.coadd_boundary_forensics import (
    DEFAULT_DISTANCE_THRESHOLDS_ARCSEC,
    DEFAULT_EDGE_DIST_BINS_ARCSEC,
    MEGAMCAM_PIXEL_SCALE_ARCSEC,
    compute_star_edge_profile,
    detect_weight_map_steps,
    fit_cv_poly2d,
)

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
STARS_H5 = Path("/project/6001537/cdaley/calibrated-all-tiles/deliver/stars.hdf5")
DR1_NORTH_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
FUNPACK = "/cvmfs/soft.computecanada.ca/easybuild/software/2023/x86-64-v4/Compiler/gcccore/cfitsio/4.5.0/bin/funpack"

N_TILES = 24
STAMP_SIZE = 64
HARVEST_DISTS_ARCSEC = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0)
STAMPS_PER_TILE_PER_CELL = 16  # 24 tiles * 16 = 384 real sky+weight stamps per (orient, d_edge)


def log(msg: str) -> None:
    print(f"[Burst 15 Stage 1] {msg}", flush=True)


def select_diverse_tiles(n_tiles: int = N_TILES) -> list[dict[str, object]]:
    """Select N diverse real UNIONS CFIS tiles spanning IQFINAL seeing quantiles."""
    img_paths = sorted(TILE_DIR.glob("CFIS.*.r.fits"))
    cands = []
    for p in img_paths:
        wpath = p.with_name(p.name.replace(".r.fits", ".r.weight.fits.fz"))
        if not wpath.exists():
            continue
        try:
            h = fits.getheader(p)
            iq = float(h.get("IQFINAL", np.nan))
            ra = float(h.get("CRVAL1", np.nan))
            dec = float(h.get("CRVAL2", np.nan))
            if not (np.isfinite(iq) and 0.45 <= iq <= 1.05 and np.isfinite(ra) and np.isfinite(dec)):
                continue
            hist = [str(x) for x in h.get("HISTORY", [])]
            exps = []
            for line in hist:
                m = re.search(r"(\d{6,7})p\.fits", line)
                if m:
                    exps.append(m.group(1))
            if len(exps) < 3:
                continue
            cands.append({
                "tile": p.name.replace(".r.fits", ""),
                "img_path": str(p),
                "wgt_path": str(wpath),
                "iqfinal": iq,
                "ra": ra,
                "dec": dec,
                "n_exps": len(exps),
                "exp_ids": exps,
            })
        except Exception:
            continue
    cands.sort(key=lambda d: (d["iqfinal"], d["tile"]))
    if len(cands) <= n_tiles:
        return cands
    idx = np.linspace(0, len(cands) - 1, n_tiles, dtype=int)
    return [cands[i] for i in idx]


def _load_stars_for_exposures(exp_ids: list[str]) -> dict[str, np.ndarray]:
    """Load unique ACCEPTED==1 PSFEx star positions & exposure-level PSF stats."""
    ra_l, dec_l, t_l, e1_l, e2_l, exp_l = [], [], [], [], [], []
    with h5py.File(STARS_H5, "r") as f:
        exps_grp = f["exposures"]
        for eid in exp_ids:
            if eid not in exps_grp:
                continue
            d = exps_grp[eid][:]
            ok = (
                (d["ACCEPTED"] == 1)
                & (d["HSM_FLAG_STAR"] == 0)
                & (d["HSM_FLAG_PSF"] == 0)
                & np.isfinite(d["HSM_T_PSF"])
                & (d["HSM_T_PSF"] > 0.05)
                & (d["HSM_T_PSF"] < 0.80)
                & (d["SNR"] > 20.0)
            )
            if not np.any(ok):
                continue
            ra_l.append(d["RA"][ok].astype(np.float64))
            dec_l.append(d["DEC"][ok].astype(np.float64))
            t_l.append(d["HSM_T_PSF"][ok].astype(np.float64))
            e1_l.append(d["HSM_G1_PSF"][ok].astype(np.float64))
            e2_l.append(d["HSM_G2_PSF"][ok].astype(np.float64))
            exp_l.append(np.full(int(np.sum(ok)), int(eid), dtype=np.int64))
    if not ra_l:
        return {
            "ra": np.empty(0), "dec": np.empty(0),
            "exp_T_med": np.empty(0), "exp_e1_med": np.empty(0), "exp_e2_med": np.empty(0),
        }
    ra_all = np.concatenate(ra_l)
    dec_all = np.concatenate(dec_l)
    t_all = np.concatenate(t_l)
    e1_all = np.concatenate(e1_l)
    e2_all = np.concatenate(e2_l)
    exp_all = np.concatenate(exp_l)

    # Exposure-level median PSF moments for empirical exposure-to-exposure jump calibration
    uniq_e = np.unique(exp_all)
    e_T = np.array([float(np.median(t_all[exp_all == u])) for u in uniq_e])
    e_e1 = np.array([float(np.median(e1_all[exp_all == u])) for u in uniq_e])
    e_e2 = np.array([float(np.median(e2_all[exp_all == u])) for u in uniq_e])

    # Deduplicate sky positions within 1.0" to get unique PSF stars on the coadd
    cosd = np.cos(np.deg2rad(np.median(dec_all)))
    xy = np.column_stack([ra_all * cosd * 3600.0, dec_all * 3600.0])
    tree = cKDTree(xy)
    used = np.zeros(len(ra_all), dtype=bool)
    u_ra, u_dec = [], []
    for i in range(len(ra_all)):
        if used[i]:
            continue
        nbrs = tree.query_ball_point(xy[i], r=1.0)
        used[nbrs] = True
        u_ra.append(float(np.mean(ra_all[nbrs])))
        u_dec.append(float(np.mean(dec_all[nbrs])))

    return {
        "ra": np.asarray(u_ra, dtype=np.float64),
        "dec": np.asarray(u_dec, dtype=np.float64),
        "exp_T_med": e_T,
        "exp_e1_med": e_e1,
        "exp_e2_med": e_e2,
    }


def _process_one_tile(args: tuple) -> dict[str, object]:
    """Process one UNIONS tile: weight edges, coadd star HSM residuals, and stamp harvest."""
    os.environ["OMP_NUM_THREADS"] = "1"
    tile_idx, info, tmpdir = args
    tile_name = str(info["tile"])
    img_path = str(info["img_path"])
    wgt_path = str(info["wgt_path"])
    unpacked = os.path.join(tmpdir, f"{tile_name}_{os.getpid()}.weight.fits")

    t0 = time.time()
    try:
        subprocess.run([FUNPACK, "-O", unpacked, wgt_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with fits.open(unpacked, memmap=False) as hf:
            w = (hf[0].data if hf[0].data is not None else hf[1].data).astype(np.float32)
    finally:
        if os.path.exists(unpacked):
            os.remove(unpacked)

    with fits.open(img_path, memmap=True) as hf:
        hdr = hf[0].header.copy()

    wcs = WCS(hdr)
    ny, nx = w.shape
    cd11 = abs(float(hdr.get("CD1_1", -MEGAMCAM_PIXEL_SCALE_ARCSEC / 3600.0)))
    px_scale = cd11 * 3600.0 if cd11 > 0 else MEGAMCAM_PIXEL_SCALE_ARCSEC

    # 1. Raw weight steps (includes bad columns/CRs) — extract scalars and free immediately!
    geom_raw = detect_weight_map_steps(
        w, step_threshold=0.15, median_size=1, min_segment_px=1, pixel_scale_arcsec=px_scale
    )
    raw_summary = {
        "frac_any": geom_raw.frac_any,
        "frac_vert": geom_raw.frac_vert,
        "frac_horiz": geom_raw.frac_horiz,
        "edge_pixel_frac_any": geom_raw.edge_pixel_frac_any,
        "edge_pixel_frac_vert": geom_raw.edge_pixel_frac_vert,
        "edge_pixel_frac_horiz": geom_raw.edge_pixel_frac_horiz,
    }
    del geom_raw

    # 2. Macro CCD-gap / N_exp boundaries (median_size=7, min_segment_px=31)
    geom_macro = detect_weight_map_steps(
        w, step_threshold=0.15, median_size=7, min_segment_px=31, pixel_scale_arcsec=px_scale
    )

    # Now load the coadd image (after distance_transform_edt peak memory is released)
    with fits.open(img_path, memmap=False) as hf:
        img = hf[0].data.astype(np.float32)

    # Save downsampled map for the first median-seeing tile (tile_idx == N_TILES // 2)
    viz_map = None
    if tile_idx == N_TILES // 2:
        step_ds = 20  # 10000 -> 500x500
        viz_map = {
            "tile": tile_name,
            "iqfinal": float(info["iqfinal"]),
            "w_ds": w[::step_ds, ::step_ds].astype(np.float32),
            "dist_any_ds": geom_macro.dist_any_arcsec[::step_ds, ::step_ds].astype(np.float32),
            "edge_v_ds": (
                geom_macro.edge_vert.reshape(500, step_ds, 500, step_ds).any(axis=(1, 3))
            ),
            "edge_h_ds": (
                geom_macro.edge_horiz.reshape(500, step_ds, 500, step_ds).any(axis=(1, 3))
            ),
        }

    # Robust sky background level and sigma on interior
    sub = img[2000:8000:4, 2000:8000:4]
    wsub = w[2000:8000:4, 2000:8000:4]
    ok_bg = np.isfinite(sub) & (wsub > 0) & (sub != 0)
    sky_med = float(np.median(sub[ok_bg]))
    sky_mad = float(1.4826 * np.median(np.abs(sub[ok_bg] - sky_med)))

    # 3. Coadd PSF-star HSM moments matched to stars.hdf5 ACCEPTED==1
    st_info = _load_stars_for_exposures(list(info["exp_ids"]))
    star_rows = {
        "d_any": [], "d_vert": [], "d_horiz": [], "is_vdom": [],
        "dt_over_t": [], "de1": [], "de2": [],
        "t_star": [], "e1_star": [], "e2_star": [],
        "w_star": [], "w_ratio": [], "x": [], "y": [],
    }
    if len(st_info["ra"]) > 20:
        xs, ys = wcs.all_world2pix(st_info["ra"], st_info["dec"], 0)
        margin = 40
        in_tile = (
            np.isfinite(xs) & np.isfinite(ys)
            & (xs >= margin) & (xs < nx - margin)
            & (ys >= margin) & (ys < ny - margin)
        )
        xs = xs[in_tile]
        ys = ys[in_tile]

        # Measure coadd HSM adaptive moments on 45x45 cutouts
        half = 22
        raw_x, raw_y, raw_T, raw_e1, raw_e2 = [], [], [], [], []
        raw_da, raw_dv, raw_dh, raw_w = [], [], [], []
        sat_limit = float(hdr.get("SATURATE", 50000.0)) * 0.85
        for x0, y0 in zip(xs, ys):
            ix, iy = int(round(x0)), int(round(y0))
            cut = img[iy - half : iy + half + 1, ix - half : ix + half + 1]
            wcut = w[iy - half : iy + half + 1, ix - half : ix + half + 1]
            if cut.shape != (2 * half + 1, 2 * half + 1):
                continue
            if np.any(wcut <= 0) or not np.all(np.isfinite(cut)):
                continue
            peak = float(np.max(cut))
            if peak > sat_limit or peak < sky_med + 15.0 * sky_mad:
                continue
            # Local border sky subtraction
            border = np.concatenate([cut[0, :], cut[-1, :], cut[1:-1, 0], cut[1:-1, -1]])
            b_med = float(np.median(border))
            sub_cut = (cut - b_med).astype(np.float64)
            try:
                gs_im = galsim.ImageD(sub_cut, scale=px_scale)
                mom = galsim.hsm.FindAdaptiveMom(gs_im, strict=False)
                if mom.moments_status != 0:
                    continue
                sig_arc = float(mom.moments_sigma) * px_scale
                T_arc2 = 2.0 * sig_arc * sig_arc
                e1 = float(mom.observed_shape.e1)
                e2 = float(mom.observed_shape.e2)
                if not (0.05 < T_arc2 < 0.85 and abs(e1) < 0.25 and abs(e2) < 0.25):
                    continue
                # Require centroid close to catalog position (reject blended/bad detections)
                dx_c = float(mom.moments_centroid.x) - (half + 1.0)
                dy_c = float(mom.moments_centroid.y) - (half + 1.0)
                if dx_c * dx_c + dy_c * dy_c > 4.0:
                    continue
                raw_x.append(float(x0))
                raw_y.append(float(y0))
                raw_T.append(T_arc2)
                raw_e1.append(e1)
                raw_e2.append(e2)
                raw_da.append(float(geom_macro.dist_any_arcsec[iy, ix]))
                raw_dv.append(float(geom_macro.dist_vert_arcsec[iy, ix]))
                raw_dh.append(float(geom_macro.dist_horiz_arcsec[iy, ix]))
                raw_w.append(float(w[iy, ix]))
            except Exception:
                continue

        if len(raw_T) >= 35:
            raw_x = np.asarray(raw_x, dtype=np.float64)
            raw_y = np.asarray(raw_y, dtype=np.float64)
            raw_T = np.asarray(raw_T, dtype=np.float64)
            raw_e1 = np.asarray(raw_e1, dtype=np.float64)
            raw_e2 = np.asarray(raw_e2, dtype=np.float64)
            raw_da = np.asarray(raw_da, dtype=np.float64)
            raw_dv = np.asarray(raw_dv, dtype=np.float64)
            raw_dh = np.asarray(raw_dh, dtype=np.float64)
            raw_w = np.asarray(raw_w, dtype=np.float64)

            # Reject size outliers (residual galaxies / binaries) > 4 MAD from tile median T
            t_med = float(np.median(raw_T))
            t_mad = max(float(1.4826 * np.median(np.abs(raw_T - t_med))), 1e-4)
            clean = np.abs(raw_T - t_med) < 4.0 * t_mad
            if np.sum(clean) >= 30:
                raw_x, raw_y = raw_x[clean], raw_y[clean]
                raw_T, raw_e1, raw_e2 = raw_T[clean], raw_e1[clean], raw_e2[clean]
                raw_da, raw_dv, raw_dh, raw_w = raw_da[clean], raw_dv[clean], raw_dh[clean], raw_w[clean]

                # 5-fold CV smooth degree-3 polynomial (coadd PSFEx proxy)
                T_poly = fit_cv_poly2d(raw_x, raw_y, raw_T, degree=3, n_folds=5, seed=1000 + tile_idx)
                e1_poly = fit_cv_poly2d(raw_x, raw_y, raw_e1, degree=3, n_folds=5, seed=2000 + tile_idx)
                e2_poly = fit_cv_poly2d(raw_x, raw_y, raw_e2, degree=3, n_folds=5, seed=3000 + tile_idx)

                dt_rel = (raw_T - T_poly) / T_poly
                de1 = raw_e1 - e1_poly
                de2 = raw_e2 - e2_poly

                # Clip extreme 5-sigma outliers (blended stars)
                ok_r = (np.abs(dt_rel) < 0.25) & (np.abs(de1) < 0.15) & (np.abs(de2) < 0.15)
                star_rows["d_any"] = raw_da[ok_r].tolist()
                star_rows["d_vert"] = raw_dv[ok_r].tolist()
                star_rows["d_horiz"] = raw_dh[ok_r].tolist()
                star_rows["is_vdom"] = (raw_dv[ok_r] <= raw_dh[ok_r]).tolist()
                star_rows["dt_over_t"] = dt_rel[ok_r].tolist()
                star_rows["de1"] = de1[ok_r].tolist()
                star_rows["de2"] = de2[ok_r].tolist()
                star_rows["t_star"] = raw_T[ok_r].tolist()
                star_rows["e1_star"] = raw_e1[ok_r].tolist()
                star_rows["e2_star"] = raw_e2[ok_r].tolist()
                star_rows["w_star"] = raw_w[ok_r].tolist()
                star_rows["w_ratio"] = (raw_w[ok_r] / geom_macro.median_weight).tolist()
                star_rows["x"] = raw_x[ok_r].tolist()
                star_rows["y"] = raw_y[ok_r].tolist()

    # 4. Harvest clean real-sky + real-weight 64x64 stamps at target d_edge for Stage 2
    rng = np.random.default_rng(7000 + tile_idx)
    half_s = STAMP_SIZE // 2
    margin_s = 120
    harvested: dict[str, dict[str, np.ndarray]] = {}
    for orient, edge_mask, dist_other in (
        ("vertical", geom_macro.edge_vert, geom_macro.dist_horiz_arcsec),
        ("horizontal", geom_macro.edge_horiz, geom_macro.dist_vert_arcsec),
    ):
        ey, ex = np.where(edge_mask[margin_s : ny - margin_s, margin_s : nx - margin_s])
        ey = ey + margin_s
        ex = ex + margin_s
        # Keep edge pixels far (> 10") from perpendicular edges so orientation is pure
        pure = dist_other[ey, ex] > 10.0
        ey, ex = ey[pure], ex[pure]
        for d_arc in HARVEST_DISTS_ARCSEC:
            key = f"{orient}_d{d_arc:.1f}"
            d_px = int(round(d_arc / px_scale))
            if len(ey) == 0:
                harvested[key] = {
                    "sky": np.empty((0, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
                    "wgt": np.empty((0, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
                }
                continue
            order = rng.permutation(len(ey))
            skies, wgts = [], []
            for idx_e in order:
                if len(skies) >= STAMPS_PER_TILE_PER_CELL:
                    break
                cy_e, cx_e = int(ey[idx_e]), int(ex[idx_e])
                # Place stamp center on the higher-weight side at distance d_px from edge
                if orient == "vertical":
                    # Edge is between cx_e and cx_e+1
                    if w[cy_e, max(cx_e - 3, 0)] >= w[cy_e, min(cx_e + 4, nx - 1)]:
                        cx = cx_e - d_px
                    else:
                        cx = cx_e + 1 + d_px
                    cy = cy_e
                else:
                    if w[max(cy_e - 3, 0), cx_e] >= w[min(cy_e + 4, ny - 1), cx_e]:
                        cy = cy_e - d_px
                    else:
                        cy = cy_e + 1 + d_px
                    cx = cx_e
                if not (margin_s <= cy < ny - margin_s and margin_s <= cx < nx - margin_s):
                    continue
                s_cut = img[cy - half_s : cy + half_s, cx - half_s : cx + half_s]
                w_cut = w[cy - half_s : cy + half_s, cx - half_s : cx + half_s]
                if np.any(w_cut <= 0) or not np.all(np.isfinite(s_cut)):
                    continue
                # Reject bright-star saturated stamps (keep realistic sky with faint neighbors!)
                if float(np.max(s_cut)) > sky_med + 80.0 * sky_mad:
                    continue
                # Subtract tile sky pedestal
                skies.append((s_cut - sky_med).astype(np.float32))
                wgts.append(w_cut.astype(np.float32))
            harvested[key] = {
                "sky": np.asarray(skies, dtype=np.float32) if skies else np.empty((0, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
                "wgt": np.asarray(wgts, dtype=np.float32) if wgts else np.empty((0, STAMP_SIZE, STAMP_SIZE), dtype=np.float32),
            }

    return {
        "tile": tile_name,
        "iqfinal": float(info["iqfinal"]),
        "ra": float(info["ra"]),
        "dec": float(info["dec"]),
        "n_exps": int(info["n_exps"]),
        "px_scale": float(px_scale),
        "sky_med": sky_med,
        "sky_mad": sky_mad,
        "macro": {
            "frac_any": geom_macro.frac_any,
            "frac_vert": geom_macro.frac_vert,
            "frac_horiz": geom_macro.frac_horiz,
            "hist_edges": geom_macro.hist_edges_arcsec.tolist(),
            "hist_any": geom_macro.hist_any.tolist(),
            "hist_vert": geom_macro.hist_vert.tolist(),
            "hist_horiz": geom_macro.hist_horiz.tolist(),
            "hist_vert_dom": geom_macro.hist_vert_dom.tolist(),
            "hist_horiz_dom": geom_macro.hist_horiz_dom.tolist(),
            "edge_pixel_frac_any": geom_macro.edge_pixel_frac_any,
            "edge_pixel_frac_vert": geom_macro.edge_pixel_frac_vert,
            "edge_pixel_frac_horiz": geom_macro.edge_pixel_frac_horiz,
            "median_step_amp_vert": geom_macro.median_step_amp_vert,
            "median_step_amp_horiz": geom_macro.median_step_amp_horiz,
            "median_weight": geom_macro.median_weight,
            "valid_frac": geom_macro.valid_frac,
        },
        "raw": raw_summary,
        "exp_psf_stats": {
            "n_matched_exps": int(len(st_info["exp_T_med"])),
            "std_T_over_T": float(np.std(st_info["exp_T_med"]) / np.mean(st_info["exp_T_med"])) if len(st_info["exp_T_med"]) >= 2 else np.nan,
            "std_e1": float(np.std(st_info["exp_e1_med"])) if len(st_info["exp_e1_med"]) >= 2 else np.nan,
            "std_e2": float(np.std(st_info["exp_e2_med"])) if len(st_info["exp_e2_med"]) >= 2 else np.nan,
            "mean_T": float(np.mean(st_info["exp_T_med"])) if len(st_info["exp_T_med"]) >= 1 else np.nan,
        },
        "stars": star_rows,
        "harvested": harvested,
        "viz_map": viz_map,
        "elapsed_s": float(time.time() - t0),
    }


def verify_euclid_dr1_star_purity() -> dict[str, object]:
    """Verify exact Euclid DR1 Wide North (north_h225, ZERO Q1) point-source purity
    of `stars.hdf5` ACCEPTED==1 PSFEx stars."""
    t0 = time.time()
    dr1_files = sorted(glob.glob(str(DR1_NORTH_H225_DIR / "dr1_*.fits")))
    d_ra, d_dec, d_pstar, d_pext = [], [], [], []
    for fpath in dr1_files:
        with fits.open(fpath, memmap=True) as hdul:
            d = hdul[1].data
            d_ra.append(np.asarray(d["m_right_ascension"], dtype=np.float64))
            d_dec.append(np.asarray(d["m_declination"], dtype=np.float64))
            d_pstar.append(np.asarray(d["m_point_like_prob"], dtype=np.float32))
            d_pext.append(np.asarray(d["m_extended_prob"], dtype=np.float32))
    d_ra = np.concatenate(d_ra)
    d_dec = np.concatenate(d_dec)
    d_pstar = np.concatenate(d_pstar)
    d_pext = np.concatenate(d_pext)

    ra_lo, ra_hi = float(np.min(d_ra)), float(np.max(d_ra))
    dec_lo, dec_hi = float(np.min(d_dec)), float(np.max(d_dec))

    # Build 3D unit-sphere KDTree for exact angular matching
    def _to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        r = np.deg2rad(ra_deg)
        dc = np.deg2rad(dec_deg)
        return np.column_stack([np.cos(dc) * np.cos(r), np.cos(dc) * np.sin(r), np.sin(dc)])

    tree = cKDTree(_to_xyz(d_ra, d_dec))

    # Sample ACCEPTED==1 stars in stars.hdf5 inside the DR1 box
    s_ra, s_dec = [], []
    with h5py.File(STARS_H5, "r") as f:
        exps = f["exposures"]
        for k in exps.keys():
            d = exps[k]
            # Fast bounding check using first/last/mid
            r0 = float(d["RA"][0])
            dc0 = float(d["DEC"][0])
            if not (ra_lo - 1.0 <= r0 <= ra_hi + 1.0 and dec_lo - 1.0 <= dc0 <= dec_hi + 1.0):
                continue
            arr = d[:]
            ok = (
                (arr["ACCEPTED"] == 1)
                & (arr["HSM_FLAG_STAR"] == 0)
                & (arr["HSM_FLAG_PSF"] == 0)
                & (arr["SNR"] > 20.0)
                & (arr["RA"] >= ra_lo) & (arr["RA"] <= ra_hi)
                & (arr["DEC"] >= dec_lo) & (arr["DEC"] <= dec_hi)
            )
            if np.any(ok):
                s_ra.append(arr["RA"][ok].astype(np.float64))
                s_dec.append(arr["DEC"][ok].astype(np.float64))

    s_ra = np.concatenate(s_ra)
    s_dec = np.concatenate(s_dec)
    # Match within 1.0 arcsec
    r_chord = 2.0 * np.sin(np.deg2rad(1.0 / 3600.0) / 2.0)
    dist, idx = tree.query(_to_xyz(s_ra, s_dec), distance_upper_bound=r_chord)
    matched = np.isfinite(dist) & (idx < len(d_ra))
    pstar_m = d_pstar[idx[matched]]
    pext_m = d_pext[idx[matched]]
    pure = (pstar_m >= 0.5) | (pext_m < 0.5)

    return {
        "dr1_source": "Euclid DR1 Wide North north_h225 (183.9 deg^2, ZERO Q1)",
        "n_dr1_objects": int(len(d_ra)),
        "n_stars_in_box": int(len(s_ra)),
        "n_matched_1arcsec": int(np.sum(matched)),
        "match_rate": float(np.mean(matched)),
        "purity_pstar_ge_0p5": float(np.mean(pstar_m >= 0.5)),
        "purity_non_extended": float(np.mean(pure)),
        "elapsed_s": float(time.time() - t0),
    }


def main() -> None:
    t_start = time.time()
    n_workers = int(os.environ.get("B15_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    tmpdir = os.environ.get("SLURM_TMPDIR", "/tmp")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log(f"Selecting {N_TILES} diverse real UNIONS CFIS tiles from {TILE_DIR}...")
    tiles = select_diverse_tiles(N_TILES)
    log(
        f"Selected {len(tiles)} tiles: IQFINAL=[{tiles[0]['iqfinal']:.3f}, {tiles[-1]['iqfinal']:.3f}], "
        f"RA=[{min(t['ra'] for t in tiles):.1f}, {max(t['ra'] for t in tiles):.1f}], "
        f"Dec=[{min(t['dec'] for t in tiles):.1f}, {max(t['dec'] for t in tiles):.1f}]"
    )

    tasks = [(i, info, tmpdir) for i, info in enumerate(tiles)]
    tile_results = []
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as pool:
        for res in pool.map(_process_one_tile, tasks):
            log(
                f"  Tile {res['tile']} (IQ={res['iqfinal']:.3f}\", n_exp={res['n_exps']}): "
                f"macro d<=3\"={100*res['macro']['frac_any'][3.0]:.1f}% "
                f"(v={100*res['macro']['frac_vert'][3.0]:.1f}%, h={100*res['macro']['frac_horiz'][3.0]:.1f}%), "
                f"n_stars={len(res['stars']['d_any'])}, {res['elapsed_s']:.1f}s"
            )
            tile_results.append(res)

    # Aggregate footprint area fractions & histograms across all 24 tiles
    hist_edges = np.asarray(tile_results[0]["macro"]["hist_edges"], dtype=np.float64)
    agg_macro: dict[str, dict[str, dict[str, float]]] = {}
    for kind in ("frac_any", "frac_vert", "frac_horiz"):
        agg_macro[kind] = {}
        for r in DEFAULT_DISTANCE_THRESHOLDS_ARCSEC:
            vals = np.array([tr["macro"][kind][r] for tr in tile_results], dtype=np.float64)
            agg_macro[kind][f"{r:.1f}"] = {
                "mean": float(np.mean(vals)),
                "se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
                "std": float(np.std(vals, ddof=1)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

    agg_raw: dict[str, dict[str, dict[str, float]]] = {}
    for kind in ("frac_any", "frac_vert", "frac_horiz"):
        agg_raw[kind] = {}
        for r in DEFAULT_DISTANCE_THRESHOLDS_ARCSEC:
            vals = np.array([tr["raw"][kind][r] for tr in tile_results], dtype=np.float64)
            agg_raw[kind][f"{r:.1f}"] = {
                "mean": float(np.mean(vals)),
                "se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
            }

    hist_any_mean = np.mean([tr["macro"]["hist_any"] for tr in tile_results], axis=0)
    hist_vert_mean = np.mean([tr["macro"]["hist_vert"] for tr in tile_results], axis=0)
    hist_horiz_mean = np.mean([tr["macro"]["hist_horiz"] for tr in tile_results], axis=0)
    hist_vdom_mean = np.mean([tr["macro"]["hist_vert_dom"] for tr in tile_results], axis=0)
    hist_hdom_mean = np.mean([tr["macro"]["hist_horiz_dom"] for tr in tile_results], axis=0)

    # Aggregate real coadd PSF-star residuals
    d_any = np.concatenate([tr["stars"]["d_any"] for tr in tile_results if tr["stars"]["d_any"]])
    is_vdom = np.concatenate([tr["stars"]["is_vdom"] for tr in tile_results if tr["stars"]["d_any"]]).astype(bool)
    dt_rel = np.concatenate([tr["stars"]["dt_over_t"] for tr in tile_results if tr["stars"]["d_any"]])
    de1 = np.concatenate([tr["stars"]["de1"] for tr in tile_results if tr["stars"]["d_any"]])
    de2 = np.concatenate([tr["stars"]["de2"] for tr in tile_results if tr["stars"]["d_any"]])
    w_ratio = np.concatenate([tr["stars"]["w_ratio"] for tr in tile_results if tr["stars"]["d_any"]])

    profiles = compute_star_edge_profile(
        d_any, is_vdom, dt_rel, de1, de2, bin_edges_arcsec=DEFAULT_EDGE_DIST_BINS_ARCSEC
    )
    log(f"Aggregated {len(d_any):,} clean coadd PSF stars across {len(tile_results)} tiles.")
    for p in profiles:
        if p.orientation == "all":
            log(
                f"  Stars d=[{p.d_lo_arcsec:.0f},{p.d_hi_arcsec:.0f})\": n={p.n_stars:5d}, "
                f"dT/T={1e3*p.mean_dt_over_t:+.2f}±{1e3*p.se_dt_over_t:.2f}e-3 (RMS={1e3*p.rms_dt_over_t:.2f}e-3), "
                f"de1={1e4*p.mean_de1:+.2f}±{1e4*p.se_de1:.2f}e-4 (RMS={1e4*p.rms_de1:.2f}e-4)"
            )

    # Exposure-to-exposure PSF scatter across the 24 tiles (calibrates Stage 2 PSF jump!)
    exp_std_T = [tr["exp_psf_stats"]["std_T_over_T"] for tr in tile_results if np.isfinite(tr["exp_psf_stats"]["std_T_over_T"])]
    exp_std_e1 = [tr["exp_psf_stats"]["std_e1"] for tr in tile_results if np.isfinite(tr["exp_psf_stats"]["std_e1"])]
    exp_std_e2 = [tr["exp_psf_stats"]["std_e2"] for tr in tile_results if np.isfinite(tr["exp_psf_stats"]["std_e2"])]
    # Dropping 1 of 5 exposures shifts the coadd mean by sigma_step = sigma_exp / sqrt(N*(N-1)) = sigma_exp / sqrt(20)
    # Dropping 2 of 5 exposures shifts by sigma_exp * sqrt(2 / (5*3)) = sigma_exp * sqrt(2/15)
    exp_jump_summary = {
        "median_exp_std_T_over_T": float(np.median(exp_std_T)),
        "median_exp_std_e1": float(np.median(exp_std_e1)),
        "median_exp_std_e2": float(np.median(exp_std_e2)),
        "implied_5to4_rms_dT_over_T": float(np.median(exp_std_T) / np.sqrt(20.0)),
        "implied_5to4_rms_de1": float(np.median(exp_std_e1) / np.sqrt(20.0)),
        "implied_5to4_rms_de2": float(np.median(exp_std_e2) / np.sqrt(20.0)),
        "implied_5to3_rms_dT_over_T": float(np.median(exp_std_T) * np.sqrt(2.0 / 15.0)),
        "implied_5to3_rms_de1": float(np.median(exp_std_e1) * np.sqrt(2.0 / 15.0)),
        "implied_5to3_rms_de2": float(np.median(exp_std_e2) * np.sqrt(2.0 / 15.0)),
    }
    log(
        f"Empirical exposure-to-exposure PSF scatter: std(T)/T={100*exp_jump_summary['median_exp_std_T_over_T']:.2f}%, "
        f"std(e1)={exp_jump_summary['median_exp_std_e1']:.4f}, std(e2)={exp_jump_summary['median_exp_std_e2']:.4f}"
    )

    # Verify Euclid DR1 star purity (ZERO Q1!)
    log("Verifying stars.hdf5 ACCEPTED==1 point-source purity in Euclid DR1 Wide North (north_h225, ZERO Q1)...")
    dr1_purity = verify_euclid_dr1_star_purity()
    log(
        f"Euclid DR1 star purity: {dr1_purity['n_matched_1arcsec']:,}/{dr1_purity['n_stars_in_box']:,} matched "
        f"({100*dr1_purity['match_rate']:.1f}%), purity(non-extended)={100*dr1_purity['purity_non_extended']:.2f}%, "
        f"purity(pstar>=0.5)={100*dr1_purity['purity_pstar_ge_0p5']:.2f}%"
    )

    # Save harvested real-tile edge stamps + viz map to NPZ
    npz_payload: dict[str, object] = {}
    for orient in ("vertical", "horizontal"):
        for d_arc in HARVEST_DISTS_ARCSEC:
            key = f"{orient}_d{d_arc:.1f}"
            skies = [tr["harvested"][key]["sky"] for tr in tile_results if len(tr["harvested"][key]["sky"]) > 0]
            wgts = [tr["harvested"][key]["wgt"] for tr in tile_results if len(tr["harvested"][key]["wgt"]) > 0]
            tids = [
                np.full(len(tr["harvested"][key]["sky"]), ti, dtype=np.int16)
                for ti, tr in enumerate(tile_results)
                if len(tr["harvested"][key]["sky"]) > 0
            ]
            npz_payload[f"sky_{key}"] = np.concatenate(skies, axis=0) if skies else np.empty((0, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
            npz_payload[f"wgt_{key}"] = np.concatenate(wgts, axis=0) if wgts else np.empty((0, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
            npz_payload[f"tid_{key}"] = np.concatenate(tids, axis=0) if tids else np.empty(0, dtype=np.int16)

    viz = next(tr["viz_map"] for tr in tile_results if tr["viz_map"] is not None)
    npz_payload["viz_w_ds"] = viz["w_ds"]
    npz_payload["viz_dist_any_ds"] = viz["dist_any_ds"]
    npz_payload["viz_edge_v_ds"] = viz["edge_v_ds"]
    npz_payload["viz_edge_h_ds"] = viz["edge_h_ds"]
    npz_payload["tile_iqfinal"] = np.array([tr["iqfinal"] for tr in tile_results], dtype=np.float32)
    npz_payload["tile_sky_mad"] = np.array([tr["sky_mad"] for tr in tile_results], dtype=np.float32)
    stamps_npz = OUT_DIR / "burst15_real_edge_stamps.npz"
    np.savez_compressed(stamps_npz, **npz_payload)
    log(f"Saved real-tile edge stamp bank to {stamps_npz} ({stamps_npz.stat().st_size / 1e6:.1f} MB)")

    # Save JSON summary
    summary = {
        "n_tiles": len(tile_results),
        "tiles": [
            {
                "tile": tr["tile"],
                "iqfinal": tr["iqfinal"],
                "ra": tr["ra"],
                "dec": tr["dec"],
                "n_exps": tr["n_exps"],
                "sky_mad": tr["sky_mad"],
                "macro_frac_any_3arcsec": tr["macro"]["frac_any"][3.0],
                "macro_frac_vert_3arcsec": tr["macro"]["frac_vert"][3.0],
                "macro_frac_horiz_3arcsec": tr["macro"]["frac_horiz"][3.0],
                "median_step_amp_vert": tr["macro"]["median_step_amp_vert"],
                "median_step_amp_horiz": tr["macro"]["median_step_amp_horiz"],
                "n_stars": len(tr["stars"]["d_any"]),
            }
            for tr in tile_results
        ],
        "viz_tile": viz["tile"],
        "viz_tile_iqfinal": viz["iqfinal"],
        "footprint_macro": agg_macro,
        "footprint_raw": agg_raw,
        "footprint_hist_edges_arcsec": hist_edges.tolist(),
        "footprint_hist_any": hist_any_mean.tolist(),
        "footprint_hist_vert": hist_vert_mean.tolist(),
        "footprint_hist_horiz": hist_horiz_mean.tolist(),
        "footprint_hist_vert_dom": hist_vdom_mean.tolist(),
        "footprint_hist_horiz_dom": hist_hdom_mean.tolist(),
        "median_step_amp_vert": float(np.median([tr["macro"]["median_step_amp_vert"] for tr in tile_results])),
        "median_step_amp_horiz": float(np.median([tr["macro"]["median_step_amp_horiz"] for tr in tile_results])),
        "exp_psf_jump_calibration": exp_jump_summary,
        "n_stars_total": int(len(d_any)),
        "star_edge_profiles": [
            {
                "orientation": p.orientation,
                "d_lo_arcsec": p.d_lo_arcsec,
                "d_hi_arcsec": p.d_hi_arcsec,
                "n_stars": p.n_stars,
                "mean_dt_over_t": p.mean_dt_over_t,
                "se_dt_over_t": p.se_dt_over_t,
                "rms_dt_over_t": p.rms_dt_over_t,
                "mean_de1": p.mean_de1,
                "se_de1": p.se_de1,
                "rms_de1": p.rms_de1,
                "mean_de2": p.mean_de2,
                "se_de2": p.se_de2,
                "rms_de2": p.rms_de2,
            }
            for p in profiles
        ],
        "star_edge_low_vs_high_w": {
            "d_le_3_low_w_n": int(np.sum((d_any <= 3.0) & (w_ratio < 0.85))),
            "d_le_3_low_w_mean_dt": float(np.mean(dt_rel[(d_any <= 3.0) & (w_ratio < 0.85)])) if np.any((d_any <= 3.0) & (w_ratio < 0.85)) else np.nan,
            "d_le_3_high_w_n": int(np.sum((d_any <= 3.0) & (w_ratio >= 0.85))),
            "d_le_3_high_w_mean_dt": float(np.mean(dt_rel[(d_any <= 3.0) & (w_ratio >= 0.85)])) if np.any((d_any <= 3.0) & (w_ratio >= 0.85)) else np.nan,
            "rms_ratio_dt_near3_vs_far10": float(
                np.sqrt(np.mean(dt_rel[d_any <= 3.0] ** 2)) / np.sqrt(np.mean(dt_rel[d_any > 10.0] ** 2))
            ),
            "rms_ratio_de1_near3_vs_far10": float(
                np.sqrt(np.mean(de1[d_any <= 3.0] ** 2)) / np.sqrt(np.mean(de1[d_any > 10.0] ** 2))
            ),
            "rms_ratio_de2_near3_vs_far10": float(
                np.sqrt(np.mean(de2[d_any <= 3.0] ** 2)) / np.sqrt(np.mean(de2[d_any > 10.0] ** 2))
            ),
        },
        "euclid_dr1_star_purity": dr1_purity,
        "elapsed_s": float(time.time() - t_start),
    }

    out_json = OUT_DIR / "burst15_weight_edges_and_stars.json"
    out_json.write_text(json.dumps(summary, indent=2))
    log(f"Done in {summary['elapsed_s']:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
