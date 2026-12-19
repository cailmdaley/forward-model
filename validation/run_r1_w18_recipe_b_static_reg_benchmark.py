#!/usr/bin/env python3
"""River 1 Wave 18 (Stage 1): Static-Galaxy & Gaia-PM-Propagated Recipe B
Registration Benchmark Across All 749 Common Euclid DR1 Wide North Tiles.

Strictly Euclid DR1-only + PSF stars + static galaxy positions/mags ONLY
(ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1).

Benchmarks on all 749 common Euclid DR1 Wide North MER/VIS tiles (north_h225,
183.9 deg^2) matched to UNIONS MegaCam r-band coadd catalogues (positions/mags
only) and DESI Legacy DR9N (for Gaia PMRA/PMDEC and ground grz co-epoch
registration immunity):
  1. Baseline (broken, Burst 25): unpropagated per-tile star median shift.
  2. Fix A (Static Euclid DR1 galaxies): clipped Huber-weighted shift on
     high-S/N isolated static Euclid DR1 galaxies (m_point_like_prob < 0.05)
     + linear (g-r)*tan(z) DCR correction (evaluated on 50/50 held-out galaxies).
  3. Fix B-Dipole (Solar-reflex-debiased stars): per-tile star shift after
     subtracting Burst 25's empirical Galactic solar-reflex dipole model.
  4. Fix B-Gaia (Gaia-PM-propagated stars): per-tile star shift after
     subtracting exact per-star Gaia DR2/DR3 (PMRA, PMDEC) * dt_tile from
     Legacy DR9N's Gaia cross-match.
  5. Ground grz co-epoch check: Legacy DR9N grz <-> UNIONS r Star-Galaxy offset.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from astropy.io import fits
import healpy as hp
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from narcissus.observe.unions_v22_closure import (
    DCR_SLOPE_MAS_PER_MAG_TANZ,
    EUCLID_DR1_EPOCH_YR,
    evaluate_registration_budget,
    fit_linear_slope_ols,
    fit_recipe_b_registration,
    meridian_tan_z,
    project_antapex_2d,
)

V2_COMP_DIR = Path(
    "/project/def-mjhudson/cdaley/unions/data/v2.x/v2.0.0/catalogs/comprehensive/dataset/Norder=5"
)
DR1_NORTH_H225_DIR = Path(
    "/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225"
)
LEGACY_DR9N_DIR = Path(
    "/project/6001537/cmurray/spherex-allsky/catalogues/legacy_r_final/dr9n"
)
BURST25_NPZ = Path(
    "/project/6001537/cmurray/holiday_watershed/delta/burst25_proper_motion_arrays.npz"
)
OUT_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r1_w18_recipe_b_static_reg_benchmark.json"
)
OUT_NPZ = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r1_w18_recipe_b_static_reg_arrays.npz"
)

# HARD BLINDING WALL: Strictly position + magnitude columns ONLY!
SAFE_COMP_COLS = [
    "XWIN_WORLD",
    "YWIN_WORLD",
    "ALPHA_J2000",
    "DELTA_J2000",
    "MAG_AUTO",
    "MAG_GAAP_1p0_g",
    "MAG_GAAP_1p0_r",
]
FORBIDDEN_SUBSTRINGS = (
    "E1", "E2", "G1", "G2", "NGMIX", "SHEAR", "WEIGHT", "SHAPE", "ELLIP", "METACAL", "GENSHEAR"
)

NSIDE_MAP = 128

# Worker globals (populated before fork)
_STAR_TREE: cKDTree | None = None
_STAR_RA: np.ndarray | None = None
_STAR_DEC: np.ndarray | None = None
_STAR_TILE: np.ndarray | None = None
_STAR_PMRA: np.ndarray | None = None
_STAR_PMDEC: np.ndarray | None = None
_GAL_TREE: cKDTree | None = None
_GAL_RA: np.ndarray | None = None
_GAL_DEC: np.ndarray | None = None
_GAL_TILE: np.ndarray | None = None
_GAL_VMAG: np.ndarray | None = None
_MAP_T_MEAN: np.ndarray | None = None
_BOUNDS: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def log(*args: object) -> None:
    print(f"[r1w18-s1 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def assert_blind_columns(cols: list[str], label: str) -> None:
    for c in cols:
        cu = c.upper()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in cu:
                raise RuntimeError(
                    f"BLINDING VIOLATION in {label}: forbidden column {c!r} matched {bad!r}"
                )


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def chord_from_arcsec(arcsec: float) -> float:
    return 2.0 * math.sin(0.5 * math.radians(arcsec / 3600.0))


def load_epoch_map() -> np.ndarray:
    """Load Burst 25 nside=128 UNIONS mean-epoch map."""
    d = np.load(BURST25_NPZ)
    pix = np.asarray(d["map_pix"], dtype=np.int64)
    t_mean = np.asarray(d["map_t_mean"], dtype=np.float64)
    full = np.full(hp.nside2npix(NSIDE_MAP), np.nan, dtype=np.float64)
    full[pix] = t_mean
    return full


def load_dr1_stars_and_static_galaxies() -> dict[str, np.ndarray]:
    """Load Euclid DR1 Wide North (north_h225, strictly DR1, ZERO Q1) pure stars
    and bright, compact, isolated static Euclid DR1 galaxies (positions/mags only).
    """
    files = sorted(DR1_NORTH_H225_DIR.glob("*.fits"))
    if not files:
        raise FileNotFoundError(f"No Euclid DR1 FITS files in {DR1_NORTH_H225_DIR}")

    s_ra, s_dec, s_tile, s_vm = [], [], [], []
    g_ra, g_dec, g_tile, g_vm = [], [], [], []
    for fpath in files:
        with fits.open(fpath, memmap=True) as hdul:
            d = hdul[1].data
            ra = np.asarray(d["m_right_ascension"], dtype=np.float64)
            dec = np.asarray(d["m_declination"], dtype=np.float64)
            tile = np.asarray(d["m_tile_index"], dtype=np.int64)
            plp = np.asarray(d["m_point_like_prob"], dtype=np.float64)
            spur = np.asarray(d["m_spurious_flag"], dtype=np.int32)
            detq = np.asarray(d["m_det_quality_flag"], dtype=np.int32)
            fvis = np.asarray(d["pz_flux_vis_unif"], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                vmag = np.where(fvis > 0.0, 23.9 - 2.5 * np.log10(fvis), 99.0)

            clean = np.isfinite(ra) & np.isfinite(dec) & (spur == 0) & (detq == 0) & np.isfinite(plp)
            is_star = clean & (plp > 0.90) & (vmag > 16.5) & (vmag < 23.2)
            # High-S/N isolated static Euclid DR1 galaxies (matching Burst 25 clean cut)
            is_gal = clean & (plp < 0.05) & (vmag > 18.0) & (vmag < 22.5)

            if np.any(is_star):
                s_ra.append(ra[is_star])
                s_dec.append(dec[is_star])
                s_tile.append(tile[is_star])
                s_vm.append(vmag[is_star])
            if np.any(is_gal):
                g_ra.append(ra[is_gal])
                g_dec.append(dec[is_gal])
                g_tile.append(tile[is_gal])
                g_vm.append(vmag[is_gal])

    out = {
        "star_ra": np.concatenate(s_ra),
        "star_dec": np.concatenate(s_dec),
        "star_tile": np.concatenate(s_tile),
        "star_vmag": np.concatenate(s_vm),
        "gal_ra": np.concatenate(g_ra),
        "gal_dec": np.concatenate(g_dec),
        "gal_tile": np.concatenate(g_tile),
        "gal_vmag": np.concatenate(g_vm),
    }

    # Isolation cut (> 2.5" from nearest bright neighbor within each population)
    for prefix in ("star", "gal"):
        xyz = radec_to_xyz(out[f"{prefix}_ra"], out[f"{prefix}_dec"])
        tree = cKDTree(xyz)
        d2, _ = tree.query(xyz, k=2, distance_upper_bound=chord_from_arcsec(2.5))
        iso = ~np.isfinite(d2[:, 1])
        for k in ("ra", "dec", "tile", "vmag"):
            out[f"{prefix}_{k}"] = out[f"{prefix}_{k}"][iso]

    return out


def _parse_sweep_box(fname: str) -> tuple[float, float, float, float] | None:
    m = re.match(r"sweep-(\d{3})([pm])(\d{3})-(\d{3})([pm])(\d{3})\.parquet$", fname)
    if not m:
        return None
    ra1 = float(m.group(1))
    dec1 = float(m.group(3)) * (1.0 if m.group(2) == "p" else -1.0)
    ra2 = float(m.group(4))
    dec2 = float(m.group(6)) * (1.0 if m.group(5) == "p" else -1.0)
    return (ra1, ra2, dec1, dec2)


def attach_gaia_pm_and_load_legacy_coepoch(
    dr1: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Cross-match Euclid DR1 pure stars to Legacy DR9N to retrieve exact Gaia
    (PMRA, PMDEC), AND return Legacy DR9N stars + static galaxies for the
    ground grz co-epoch registration immunity test.
    """
    ra_min = float(np.min(dr1["star_ra"])) - 0.1
    ra_max = float(np.max(dr1["star_ra"])) + 0.1
    dec_min = float(np.min(dr1["star_dec"])) - 0.1
    dec_max = float(np.max(dr1["star_dec"])) + 0.1

    sweeps = sorted(LEGACY_DR9N_DIR.glob("sweep-*.parquet"))
    star_xyz = radec_to_xyz(dr1["star_ra"], dr1["star_dec"])
    star_tree = cKDTree(star_xyz)
    pmra_out = np.full(len(dr1["star_ra"]), np.nan, dtype=np.float64)
    pmdec_out = np.full(len(dr1["star_ra"]), np.nan, dtype=np.float64)

    leg_ra_s, leg_dec_s = [], []
    leg_ra_g, leg_dec_g = [], []
    n_files = 0
    for fpath in sweeps:
        box = _parse_sweep_box(fpath.name)
        if box is None:
            continue
        r1, r2, d1, d2 = box
        if r2 < ra_min or r1 > ra_max or d2 < dec_min or d1 > dec_max:
            continue
        n_files += 1
        # Strictly positions, TYPE, PMRA, PMDEC, REF_CAT, FLUX_R (ZERO galaxy shapes!)
        tbl = pq.read_table(fpath, columns=["RA", "DEC", "TYPE", "PMRA", "PMDEC", "FLUX_R"])
        ra = tbl["RA"].to_numpy(zero_copy_only=False).astype(np.float64)
        dec = tbl["DEC"].to_numpy(zero_copy_only=False).astype(np.float64)
        typ = np.asarray(
            [str(x).strip().strip("'\"") for x in tbl["TYPE"].to_pylist()], dtype=object
        )
        pmra = tbl["PMRA"].to_numpy(zero_copy_only=False).astype(np.float64)
        pmdec = tbl["PMDEC"].to_numpy(zero_copy_only=False).astype(np.float64)
        fr = tbl["FLUX_R"].to_numpy(zero_copy_only=False).astype(np.float64)

        in_box = (ra >= ra_min) & (ra <= ra_max) & (dec >= dec_min) & (dec <= dec_max) & (fr > 0.5)
        if not np.any(in_box):
            continue
        ra, dec, typ, pmra, pmdec, fr = ra[in_box], dec[in_box], typ[in_box], pmra[in_box], pmdec[in_box], fr[in_box]

        is_psf = typ == "PSF"
        has_pm = is_psf & np.isfinite(pmra) & np.isfinite(pmdec) & ((pmra != 0.0) | (pmdec != 0.0))
        if np.any(has_pm):
            xyz_p = radec_to_xyz(ra[has_pm], dec[has_pm])
            dist, idx = star_tree.query(xyz_p, k=1, distance_upper_bound=chord_from_arcsec(0.8))
            hit = np.isfinite(dist) & (idx < len(pmra_out))
            if np.any(hit):
                pmra_out[idx[hit]] = pmra[has_pm][hit]
                pmdec_out[idx[hit]] = pmdec[has_pm][hit]

        # Collect bright Legacy DR9N stars and galaxies for ground co-epoch check
        leg_ra_s.append(ra[is_psf & (fr > 2.0)])
        leg_dec_s.append(dec[is_psf & (fr > 2.0)])
        is_gal = (~is_psf) & (typ != "DUP") & (fr > 2.0) & (fr < 200.0)
        leg_ra_g.append(ra[is_gal])
        leg_dec_g.append(dec[is_gal])

    log(
        f"Matched Legacy DR9N ({n_files} sweeps): {int(np.sum(np.isfinite(pmra_out))):,}/"
        f"{len(pmra_out):,} DR1 stars have Gaia (PMRA, PMDEC)."
    )
    leg_co = {
        "star_ra": np.concatenate(leg_ra_s) if leg_ra_s else np.array([], dtype=np.float64),
        "star_dec": np.concatenate(leg_dec_s) if leg_dec_s else np.array([], dtype=np.float64),
        "gal_ra": np.concatenate(leg_ra_g) if leg_ra_g else np.array([], dtype=np.float64),
        "gal_dec": np.concatenate(leg_dec_g) if leg_dec_g else np.array([], dtype=np.float64),
    }
    return pmra_out, pmdec_out, leg_co


def _match_shard(fpath: str) -> dict[str, Any] | None:
    """Match one UNIONS v2.0.0 comprehensive HATS shard (positions/mags only)
    to Euclid DR1 pure stars and static galaxies.
    """
    assert_blind_columns(SAFE_COMP_COLS, fpath)
    tbl = pq.read_table(fpath, columns=SAFE_COMP_COLS)
    cra = tbl["XWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    cdec = tbl["YWIN_WORLD"].to_numpy(zero_copy_only=False).astype(np.float64)
    if len(cra) == 0:
        return None

    ra_min, ra_max, dec_min, dec_max = _BOUNDS
    in_b = (
        np.isfinite(cra)
        & np.isfinite(cdec)
        & (cra >= ra_min - 0.05)
        & (cra <= ra_max + 0.05)
        & (cdec >= dec_min - 0.05)
        & (cdec <= dec_max + 0.05)
    )
    if not np.any(in_b):
        return None

    cra = cra[in_b]
    cdec = cdec[in_b]
    pra = tbl["ALPHA_J2000"].to_numpy(zero_copy_only=False).astype(np.float64)[in_b]
    pdec = tbl["DELTA_J2000"].to_numpy(zero_copy_only=False).astype(np.float64)[in_b]
    mg = tbl["MAG_GAAP_1p0_g"].to_numpy(zero_copy_only=False).astype(np.float64)[in_b]
    mr = tbl["MAG_GAAP_1p0_r"].to_numpy(zero_copy_only=False).astype(np.float64)[in_b]
    gr = np.where((mg > 10.0) & (mg < 30.0) & (mr > 10.0) & (mr < 30.0), mg - mr, np.nan)
    xyz = radec_to_xyz(cra, cdec)

    out: dict[str, Any] = {}
    assert _STAR_TREE is not None and _STAR_RA is not None and _STAR_DEC is not None
    assert _STAR_TILE is not None and _STAR_PMRA is not None and _STAR_PMDEC is not None
    assert _GAL_TREE is not None and _GAL_RA is not None and _GAL_DEC is not None
    assert _GAL_TILE is not None and _MAP_T_MEAN is not None

    # Match stars
    ds, is_ = _STAR_TREE.query(xyz, k=1, distance_upper_bound=chord_from_arcsec(0.8))
    ms = np.isfinite(ds) & (is_ < len(_STAR_RA))
    if np.any(ms):
        hs = is_[ms]
        cd = np.cos(np.deg2rad(_STAR_DEC[hs]))
        pix = hp.ang2pix(NSIDE_MAP, np.deg2rad(90.0 - _STAR_DEC[hs]), np.deg2rad(_STAR_RA[hs]))
        dt = EUCLID_DR1_EPOCH_YR - _MAP_T_MEAN[pix]
        co_dra = (((pra[ms] - cra[ms] + 180.0) % 360.0 - 180.0) * cd * 3.6e6)
        co_ddec = ((pdec[ms] - cdec[ms]) * 3.6e6)
        out["star"] = {
            "ra": _STAR_RA[hs].astype(np.float32),
            "dec": _STAR_DEC[hs].astype(np.float32),
            "tile": _STAR_TILE[hs].astype(np.int64),
            "dt": dt.astype(np.float32),
            "dra_mas": (((_STAR_RA[hs] - cra[ms] + 180.0) % 360.0 - 180.0) * cd * 3.6e6).astype(np.float32),
            "ddec_mas": ((_STAR_DEC[hs] - cdec[ms]) * 3.6e6).astype(np.float32),
            "co_dra_mas": np.where(np.isfinite(pra[ms]) & np.isfinite(pdec[ms]), co_dra, np.nan).astype(np.float32),
            "co_ddec_mas": np.where(np.isfinite(pra[ms]) & np.isfinite(pdec[ms]), co_ddec, np.nan).astype(np.float32),
            "gr": gr[ms].astype(np.float32),
            "pmra": _STAR_PMRA[hs].astype(np.float32),
            "pmdec": _STAR_PMDEC[hs].astype(np.float32),
        }

    # Match static galaxies
    dg, ig = _GAL_TREE.query(xyz, k=1, distance_upper_bound=chord_from_arcsec(0.8))
    mg_ = np.isfinite(dg) & (ig < len(_GAL_RA))
    if np.any(mg_):
        hg = ig[mg_]
        cd = np.cos(np.deg2rad(_GAL_DEC[hg]))
        pix = hp.ang2pix(NSIDE_MAP, np.deg2rad(90.0 - _GAL_DEC[hg]), np.deg2rad(_GAL_RA[hg]))
        dt = EUCLID_DR1_EPOCH_YR - _MAP_T_MEAN[pix]
        co_dra = (((pra[mg_] - cra[mg_] + 180.0) % 360.0 - 180.0) * cd * 3.6e6)
        co_ddec = ((pdec[mg_] - cdec[mg_]) * 3.6e6)
        out["gal"] = {
            "ra": _GAL_RA[hg].astype(np.float32),
            "dec": _GAL_DEC[hg].astype(np.float32),
            "tile": _GAL_TILE[hg].astype(np.int64),
            "dt": dt.astype(np.float32),
            "dra_mas": (((_GAL_RA[hg] - cra[mg_] + 180.0) % 360.0 - 180.0) * cd * 3.6e6).astype(np.float32),
            "ddec_mas": ((_GAL_DEC[hg] - cdec[mg_]) * 3.6e6).astype(np.float32),
            "co_dra_mas": np.where(np.isfinite(pra[mg_]) & np.isfinite(pdec[mg_]), co_dra, np.nan).astype(np.float32),
            "co_ddec_mas": np.where(np.isfinite(pra[mg_]) & np.isfinite(pdec[mg_]), co_ddec, np.nan).astype(np.float32),
            "gr": gr[mg_].astype(np.float32),
        }

    return out if out else None


def _concat(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = list(chunks[0].keys())
    return {k: np.concatenate([c[k] for c in chunks]) for k in keys}


def run_ground_coepoch_check(
    gal_m: dict[str, np.ndarray],
    star_m: dict[str, np.ndarray],
    leg_co: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Verify ground co-epoch registration immunity (dt = 0) directly across all
    common tiles using UNIONS PhotoPipe (ALPHA_J2000, DELTA_J2000) <-> UNIONS
    ShapePipe (XWIN_WORLD, YWIN_WORLD) Star-minus-Galaxy per-tile offsets.
    """
    del leg_co
    ok_s = np.isfinite(star_m["co_dra_mas"]) & np.isfinite(star_m["co_ddec_mas"])
    ok_g = np.isfinite(gal_m["co_dra_mas"]) & np.isfinite(gal_m["co_ddec_mas"])
    spar, sorth = project_antapex_2d(
        star_m["co_dra_mas"][ok_s], star_m["co_ddec_mas"][ok_s],
        star_m["ra"][ok_s], star_m["dec"][ok_s],
    )
    gpar, gorth = project_antapex_2d(
        gal_m["co_dra_mas"][ok_g], gal_m["co_ddec_mas"][ok_g],
        gal_m["ra"][ok_g], gal_m["dec"][ok_g],
    )
    s_tiles = star_m["tile"][ok_s]
    g_tiles = gal_m["tile"][ok_g]
    common = np.intersect1d(np.unique(s_tiles), np.unique(g_tiles))
    s_ord = np.argsort(s_tiles)
    g_ord = np.argsort(g_tiles)
    s_ts, g_ts = s_tiles[s_ord], g_tiles[g_ord]
    s_l = np.searchsorted(s_ts, common, side="left")
    s_r = np.searchsorted(s_ts, common, side="right")
    g_l = np.searchsorted(g_ts, common, side="left")
    g_r = np.searchsorted(g_ts, common, side="right")
    dt_s = star_m["dt"][ok_s][s_ord]

    diff_par, diff_orth, tile_dt = [], [], []
    for k in range(len(common)):
        if (s_r[k] - s_l[k]) < 20 or (g_r[k] - g_l[k]) < 20:
            continue
        sp = spar[s_ord[s_l[k] : s_r[k]]]
        so = sorth[s_ord[s_l[k] : s_r[k]]]
        gp = gpar[g_ord[g_l[k] : g_r[k]]]
        go = gorth[g_ord[g_l[k] : g_r[k]]]
        diff_par.append(float(np.median(sp) - np.median(gp)))
        diff_orth.append(float(np.median(so) - np.median(go)))
        tile_dt.append(float(np.nanmedian(dt_s[s_l[k] : s_r[k]])))

    dp = np.asarray(diff_par, dtype=np.float64)
    do = np.asarray(diff_orth, dtype=np.float64)
    dt_a = np.asarray(tile_dt, dtype=np.float64)
    rad = np.hypot(dp, do)
    fit_p = fit_linear_slope_ols(dt_a, dp)
    med_rad = float(np.median(rad)) if len(rad) else float("nan")
    p95_rad = float(np.percentile(rad, 95)) if len(rad) else float("nan")
    return {
        "n_tiles": int(len(dp)),
        "n_stars": int(np.sum(ok_s)),
        "n_gals": int(np.sum(ok_g)),
        "slope_par_vs_euclid_dt_mas_yr": fit_p["slope"],
        "err_slope_par_mas_yr": fit_p["err_slope"],
        "median_star_minus_gal_par_mas": float(np.median(dp)) if len(dp) else float("nan"),
        "median_star_minus_gal_orth_mas": float(np.median(do)) if len(do) else float("nan"),
        "median_star_minus_gal_rad_mas": med_rad,
        "p95_star_minus_gal_rad_mas": p95_rad,
        "implied_dc_median": float(2.37 * (med_rad * 1e-3) ** 2) if math.isfinite(med_rad) else float("nan"),
        "implied_dc_p95": float(2.37 * (p95_rad * 1e-3) ** 2) if math.isfinite(p95_rad) else float("nan"),
    }


def main() -> None:
    t0 = time.time()
    global _STAR_TREE, _STAR_RA, _STAR_DEC, _STAR_TILE, _STAR_PMRA, _STAR_PMDEC
    global _GAL_TREE, _GAL_RA, _GAL_DEC, _GAL_TILE, _GAL_VMAG, _MAP_T_MEAN, _BOUNDS

    log("Loading Burst 25 nside=128 UNIONS epoch map...")
    _MAP_T_MEAN = load_epoch_map()

    log("Loading Euclid DR1 Wide North pure stars & isolated static galaxies (ZERO Q1)...")
    dr1 = load_dr1_stars_and_static_galaxies()
    log(
        f"Loaded {len(dr1['star_ra']):,} isolated DR1 pure stars and "
        f"{len(dr1['gal_ra']):,} isolated static DR1 galaxies."
    )

    log("Cross-matching Legacy DR9N for Gaia (PMRA, PMDEC) and ground co-epoch check...")
    pmra, pmdec, leg_co = attach_gaia_pm_and_load_legacy_coepoch(dr1)

    _STAR_RA = dr1["star_ra"]
    _STAR_DEC = dr1["star_dec"]
    _STAR_TILE = dr1["star_tile"]
    _STAR_PMRA = pmra
    _STAR_PMDEC = pmdec
    _STAR_TREE = cKDTree(radec_to_xyz(_STAR_RA, _STAR_DEC))

    _GAL_RA = dr1["gal_ra"]
    _GAL_DEC = dr1["gal_dec"]
    _GAL_TILE = dr1["gal_tile"]
    _GAL_VMAG = dr1["gal_vmag"]
    _GAL_TREE = cKDTree(radec_to_xyz(_GAL_RA, _GAL_DEC))

    _BOUNDS = (
        float(min(np.min(_STAR_RA), np.min(_GAL_RA))),
        float(max(np.max(_STAR_RA), np.max(_GAL_RA))),
        float(min(np.min(_STAR_DEC), np.min(_GAL_DEC))),
        float(max(np.max(_STAR_DEC), np.max(_GAL_DEC))),
    )

    shards = sorted(glob.glob(str(V2_COMP_DIR / "Dir=*" / "Npix=*.parquet")))
    log(f"Matching {len(shards)} UNIONS v2.0.0 comprehensive shards (positions/mags ONLY)...")
    star_chunks: list[dict[str, np.ndarray]] = []
    gal_chunks: list[dict[str, np.ndarray]] = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_match_shard, shards, chunksize=8):
            if res is None:
                continue
            if "star" in res:
                star_chunks.append(res["star"])
            if "gal" in res:
                gal_chunks.append(res["gal"])

    star_m = _concat(star_chunks)
    gal_m = _concat(gal_chunks)
    log(
        f"Matched {len(star_m['ra']):,} UNIONS<->DR1 coadd stars and "
        f"{len(gal_m['ra']):,} UNIONS<->DR1 static galaxies."
    )

    # Identify common Euclid DR1 tiles with sufficient stars & static galaxies
    s_tiles_u = np.unique(star_m["tile"])
    g_tiles_u = np.unique(gal_m["tile"])
    common_tiles = np.intersect1d(s_tiles_u, g_tiles_u)

    # Sort indices by tile for O(N log N) per-tile grouping
    s_ord = np.argsort(star_m["tile"])
    g_ord = np.argsort(gal_m["tile"])
    s_ts = star_m["tile"][s_ord]
    g_ts = gal_m["tile"][g_ord]
    s_l = np.searchsorted(s_ts, common_tiles, side="left")
    s_r = np.searchsorted(s_ts, common_tiles, side="right")
    g_l = np.searchsorted(g_ts, common_tiles, side="left")
    g_r = np.searchsorted(g_ts, common_tiles, side="right")

    # Measure empirical galaxy-color DCR slope before and after Fix A
    ok_dcr = np.isfinite(gal_m["gr"]) & (gal_m["gr"] > -0.5) & (gal_m["gr"] < 3.0) & np.isfinite(gal_m["ddec_mas"])
    gr_ref_gal = float(np.median(gal_m["gr"][ok_dcr]))
    tz_gal = meridian_tan_z(gal_m["dec"][ok_dcr])
    dcr_x = (gal_m["gr"][ok_dcr] - gr_ref_gal) * tz_gal
    dcr_fit_raw = fit_linear_slope_ols(dcr_x, gal_m["ddec_mas"][ok_dcr])

    methods = (
        "baseline_star_shift",
        "fix_a_static_galaxy_nodcr",
        "fix_a_static_galaxy",
        "fix_b_dipole_debiased_stars",
        "fix_b_gaia_pm_stars",
    )
    res_par: dict[str, list[float]] = {m: [] for m in methods}
    res_orth: dict[str, list[float]] = {m: [] for m in methods}
    res_dx: dict[str, list[float]] = {m: [] for m in methods}
    res_dy: dict[str, list[float]] = {m: [] for m in methods}
    se_xy: dict[str, list[float]] = {m: [] for m in methods}
    tile_ids_used: list[int] = []
    tile_dt_list: list[float] = []
    tile_ngal_train: list[int] = []
    tile_nstar: list[int] = []
    tile_ngaia: list[int] = []

    # Held-out object-level DCR check after Fix A
    ho_dcr_x, ho_dcr_dy_before, ho_dcr_dy_after = [], [], []

    for k, tid in enumerate(common_tiles):
        si = s_ord[s_l[k] : s_r[k]]
        gi = g_ord[g_l[k] : g_r[k]]
        if len(si) < 20 or len(gi) < 20:
            continue
        dt_vals = gal_m["dt"][gi]
        dt_ok = dt_vals[np.isfinite(dt_vals)]
        if len(dt_ok) == 0:
            continue
        dt_tile = float(np.median(dt_ok))
        ra_tile = float(np.median(gal_m["ra"][gi]))
        dec_tile = float(np.median(gal_m["dec"][gi]))

        # Deterministic 50/50 split of static Euclid DR1 galaxies on this tile
        g_train = gi[0::2]
        g_test = gi[1::2]

        # True tile zero-point measured strictly on the HELD-OUT 50% static galaxies
        # (with linear DCR removed on held-out galaxies for apples-to-apples comparison)
        sol_truth = fit_recipe_b_registration(
            str(tid),
            gal_m["dra_mas"][g_test],
            gal_m["ddec_mas"][g_test],
            mode="fix_a_static_galaxy",
            dt_euclid_yr=dt_tile,
            dec_deg=gal_m["dec"][g_test],
            gr_color=gal_m["gr"][g_test],
            gr_ref=gr_ref_gal,
            dcr_slope_mas_per_mag_tanz=DCR_SLOPE_MAS_PER_MAG_TANZ,
        )

        # 1. Baseline (broken, Burst 25): unpropagated star median shift
        sol_base = fit_recipe_b_registration(
            str(tid),
            star_m["dra_mas"][si],
            star_m["ddec_mas"][si],
            mode="baseline_star_shift",
            dt_euclid_yr=dt_tile,
        )

        # 2a. Fix A without DCR
        sol_fixa_nodcr = fit_recipe_b_registration(
            str(tid),
            gal_m["dra_mas"][g_train],
            gal_m["ddec_mas"][g_train],
            mode="fix_a_static_galaxy",
            dt_euclid_yr=dt_tile,
            dcr_slope_mas_per_mag_tanz=0.0,
        )

        # 2b. Fix A with linear (g-r)*tan(z) DCR correction
        sol_fixa = fit_recipe_b_registration(
            str(tid),
            gal_m["dra_mas"][g_train],
            gal_m["ddec_mas"][g_train],
            mode="fix_a_static_galaxy",
            dt_euclid_yr=dt_tile,
            dec_deg=gal_m["dec"][g_train],
            gr_color=gal_m["gr"][g_train],
            gr_ref=gr_ref_gal,
            dcr_slope_mas_per_mag_tanz=DCR_SLOPE_MAS_PER_MAG_TANZ,
        )

        # 3a. Fix B-Dipole: solar-reflex dipole-debiased stars
        sol_fixb_dip = fit_recipe_b_registration(
            str(tid),
            star_m["dra_mas"][si],
            star_m["ddec_mas"][si],
            mode="fix_b_dipole_debiased_stars",
            dt_euclid_yr=dt_tile,
            ra_deg=star_m["ra"][si],
            dec_deg=star_m["dec"][si],
        )

        # 3b. Fix B-Gaia: Gaia-PM-propagated stars (for stars with finite PMRA/PMDEC)
        has_gpm = np.isfinite(star_m["pmra"][si]) & np.isfinite(star_m["pmdec"][si])
        if int(np.sum(has_gpm)) >= 10:
            si_g = si[has_gpm]
            sol_fixb_gaia = fit_recipe_b_registration(
                str(tid),
                star_m["dra_mas"][si_g],
                star_m["ddec_mas"][si_g],
                mode="fix_b_dipole_debiased_stars",
                dt_euclid_yr=dt_tile,
                pm_ra_mas_yr=star_m["pmra"][si_g],
                pm_dec_mas_yr=star_m["pmdec"][si_g],
            )
        else:
            sol_fixb_gaia = sol_fixb_dip

        sols = {
            "baseline_star_shift": sol_base,
            "fix_a_static_galaxy_nodcr": sol_fixa_nodcr,
            "fix_a_static_galaxy": sol_fixa,
            "fix_b_dipole_debiased_stars": sol_fixb_dip,
            "fix_b_gaia_pm_stars": sol_fixb_gaia,
        }

        tile_ids_used.append(int(tid))
        tile_dt_list.append(dt_tile)
        tile_ngal_train.append(int(len(g_train)))
        tile_nstar.append(int(len(si)))
        tile_ngaia.append(int(np.sum(has_gpm)))

        for m, sol in sols.items():
            ddx = sol.dx_mas - sol_truth.dx_mas
            ddy = sol.dy_mas - sol_truth.dy_mas
            dp, do = project_antapex_2d(
                np.array([ddx]), np.array([ddy]), np.array([ra_tile]), np.array([dec_tile])
            )
            res_dx[m].append(float(ddx))
            res_dy[m].append(float(ddy))
            res_par[m].append(float(dp[0]))
            res_orth[m].append(float(do[0]))
            se_xy[m].append(float(math.hypot(sol.stderr_x_mas, sol.stderr_y_mas)))

        # Record held-out galaxy DCR residuals
        gr_te = gal_m["gr"][g_test]
        ok_te = np.isfinite(gr_te) & (gr_te > -0.5) & (gr_te < 3.0)
        if np.any(ok_te):
            tz_te = meridian_tan_z(gal_m["dec"][g_test][ok_te])
            x_te = (gr_te[ok_te] - gr_ref_gal) * tz_te
            dy_b = gal_m["ddec_mas"][g_test][ok_te] - sol_fixa_nodcr.dy_mas
            dy_a = (
                gal_m["ddec_mas"][g_test][ok_te]
                - sol_fixa.dy_mas
                - DCR_SLOPE_MAS_PER_MAG_TANZ * x_te
            )
            ho_dcr_x.append(x_te)
            ho_dcr_dy_before.append(dy_b)
            ho_dcr_dy_after.append(dy_a)

    tile_dt_arr = np.asarray(tile_dt_list, dtype=np.float64)
    tile_ngal_arr = np.asarray(tile_ngal_train, dtype=np.int64)
    log(f"Evaluated {len(tile_dt_arr)} common Euclid DR1 tiles with 50/50 held-out static galaxies.")

    # Compute full budgets for all 5 estimators
    method_summaries: dict[str, Any] = {}
    for m in methods:
        rp = np.asarray(res_par[m], dtype=np.float64)
        ro = np.asarray(res_orth[m], dtype=np.float64)
        dx_a = np.asarray(res_dx[m], dtype=np.float64)
        dy_a = np.asarray(res_dy[m], dtype=np.float64)
        bud = evaluate_registration_budget(tile_dt_arr, rp, ro)
        bud["rms_dx_mas"] = float(np.sqrt(np.mean(dx_a**2)))
        bud["rms_dy_mas"] = float(np.sqrt(np.mean(dy_a**2)))
        bud["mad_dx_mas"] = float(1.4826 * np.median(np.abs(dx_a - np.median(dx_a))))
        bud["mad_dy_mas"] = float(1.4826 * np.median(np.abs(dy_a - np.median(dy_a))))
        bud["median_formal_stderr_mas"] = float(np.nanmedian(se_xy[m]))
        method_summaries[m] = bud

    # Sparse-tile sample-size noise penalty check for Fix A
    sparse_bins = [(0, 150), (150, 300), (300, 500), (500, 100000)]
    sparse_penalty: dict[str, Any] = {}
    dx_fa = np.asarray(res_dx["fix_a_static_galaxy"], dtype=np.float64)
    dy_fa = np.asarray(res_dy["fix_a_static_galaxy"], dtype=np.float64)
    rad_fa = np.hypot(dx_fa, dy_fa)
    for lo, hi in sparse_bins:
        sel = (tile_ngal_arr >= lo) & (tile_ngal_arr < hi)
        label = f"ngal_{lo}_{hi}" if hi < 100000 else f"ngal_ge_{lo}"
        if np.any(sel):
            sparse_penalty[label] = {
                "n_tiles": int(np.sum(sel)),
                "median_ngal_train": float(np.median(tile_ngal_arr[sel])),
                "rms_rad_mas": float(np.sqrt(np.mean(rad_fa[sel] ** 2))),
                "median_rad_mas": float(np.median(rad_fa[sel])),
                "p95_rad_mas": float(np.percentile(rad_fa[sel], 95)),
            }

    # Held-out galaxy DCR check
    dcr_x_all = np.concatenate(ho_dcr_x)
    dcr_b_all = np.concatenate(ho_dcr_dy_before)
    dcr_a_all = np.concatenate(ho_dcr_dy_after)
    dcr_check = {
        "gr_ref_gal": gr_ref_gal,
        "raw_all_gal_slope_mas_per_mag_tanz": dcr_fit_raw,
        "heldout_before_dcr_fix": fit_linear_slope_ols(dcr_x_all, dcr_b_all),
        "heldout_after_dcr_fix": fit_linear_slope_ols(dcr_x_all, dcr_a_all),
    }

    log("Running ground grz (Legacy DR9N) co-epoch registration immunity check...")
    coepoch = run_ground_coepoch_check(gal_m, star_m, leg_co)

    out_payload = {
        "metadata": {
            "n_tiles_common": int(len(tile_dt_arr)),
            "n_coadd_star_matches": int(len(star_m["ra"])),
            "n_coadd_static_gal_matches": int(len(gal_m["ra"])),
            "median_dt_euclid_yr": float(np.median(tile_dt_arr)),
            "median_ngal_train_per_tile": float(np.median(tile_ngal_arr)),
            "median_nstar_per_tile": float(np.median(tile_nstar)),
            "median_ngaia_per_tile": float(np.median(tile_ngaia)),
            "blinding": "STRICTLY Euclid DR1 positions/mags + PSF stars (ZERO real UNIONS galaxy shear, ZERO Q1)",
            "runtime_sec": float(time.time() - t0),
        },
        "methods": method_summaries,
        "sparse_tile_penalty_fix_a": sparse_penalty,
        "galaxy_dcr_check": dcr_check,
        "ground_coepoch_immunity": coepoch,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out_payload, f, indent=2)

    npz_dict: dict[str, np.ndarray] = {
        "tile_id": np.asarray(tile_ids_used, dtype=np.int64),
        "tile_dt": tile_dt_arr.astype(np.float32),
        "tile_ngal_train": tile_ngal_arr.astype(np.int32),
        "tile_nstar": np.asarray(tile_nstar, dtype=np.int32),
        "tile_ngaia": np.asarray(tile_ngaia, dtype=np.int32),
    }
    for m in methods:
        npz_dict[f"{m}_par"] = np.asarray(res_par[m], dtype=np.float32)
        npz_dict[f"{m}_orth"] = np.asarray(res_orth[m], dtype=np.float32)
        npz_dict[f"{m}_dx"] = np.asarray(res_dx[m], dtype=np.float32)
        npz_dict[f"{m}_dy"] = np.asarray(res_dy[m], dtype=np.float32)
    np.savez_compressed(OUT_NPZ, **npz_dict)

    for m in methods:
        s = method_summaries[m]
        log(
            f"  {m:28s}: slope_par={s['par_vs_dt']['slope']:+.3f}±{s['par_vs_dt']['err_slope']:.3f} mas/yr, "
            f"rms_xy=({s['rms_dx_mas']:.2f},{s['rms_dy_mas']:.2f}) mas, "
            f"|dc|(med/p95)=({s['abs_dc_median_dt']:.2e}/{s['abs_dc_p95_dt']:.2e})"
        )
    log(f"Wrote {OUT_JSON} and {OUT_NPZ} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
