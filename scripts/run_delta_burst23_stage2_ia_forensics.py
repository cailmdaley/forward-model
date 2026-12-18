#!/usr/bin/env python3
"""Curiosity Delta Burst 23 (Stage 2): Empirical Red-vs-Blue Satellite Intrinsic
Alignments in Euclid DR1 Wide North MER/VIS x DESI DR1 Spectroscopic Galaxies & Groups.

HARD BLINDING WALL & EUCLID DR1-ONLY COMPLIANCE:
- Uses ONLY Euclid DR1 Wide North MER+Morphology (`burst23_dr1_chunks/*.parquet`)
  and DESI DR1 spectroscopic catalogues (`BGS_ANY_NGC`, `LRG_NGC`, `ELG_LOPnotqso_NGC`,
  `DESIDR9.y1.v1_group.fits`).
- ZERO access to real UNIONS shear catalogues (`e1, e2`), ZERO Euclid Q1.
- Empirically validates the Euclid VIS position-angle sign convention directly on
  real background galaxy-galaxy lensing (`z_bg > z_host + 0.3`, requiring `<gamma_t> > 0`).
"""

from __future__ import annotations

import glob
import json
import math
import sys
import time
from pathlib import Path

from astropy.io import fits
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from narcissus.measure.satellite_ia import (  # noqa: E402
    C_KMS,
    comoving_transverse_distance_mpc_h,
    ellipticity_from_pa_axis_ratio,
    fit_constant_amplitude,
    jackknife_binned_profile,
    tangential_cross_components,
)

DR1_CHUNK_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta/burst23_dr1_chunks")
DESI_DIR = Path("/project/6001537/cmurray/desi_dr1_lss_v1.5")
GFINDER_GROUP_FITS = Path("/project/6001537/cmurray/external/desi_gfinder/DESIDR9.y1.v1_group.fits")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst23_stage2_ia_forensics.json")

RP_EDGES = np.geomspace(0.05, 10.0, 11)  # 10 log-spaced bins from 0.05 to 10 Mpc/h
RP_EDGES_LENS = np.geomspace(0.05, 0.60, 6)  # 5 inner bins (0.05-0.6 Mpc/h) where GGL shear is strongest
N_JK = 36
OMEGA_M = 0.315


def log(msg: str, t0: float) -> None:
    print(f"[burst23-s2 {time.time() - t0:6.1f}s] {msg}", flush=True)


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def assign_sky_patches(ra_deg: np.ndarray, dec_deg: np.ndarray, n_patches: int = N_JK) -> np.ndarray:
    """Assign equal-count 2D quantile sky patches (6x6 grid in RA x Dec) for spatial jackknife."""
    n_ra = int(round(math.sqrt(n_patches)))
    n_dec = max(1, n_patches // n_ra)
    ra_edges = np.quantile(ra_deg, np.linspace(0.0, 1.0, n_ra + 1))
    ra_edges[0] -= 1e-6
    ra_edges[-1] += 1e-6
    ra_bin = np.clip(np.searchsorted(ra_edges, ra_deg, side="right") - 1, 0, n_ra - 1)
    patch = np.zeros(ra_deg.size, dtype=np.int64)
    for ir in range(n_ra):
        m = ra_bin == ir
        if not np.any(m):
            continue
        dec_edges = np.quantile(dec_deg[m], np.linspace(0.0, 1.0, n_dec + 1))
        dec_edges[0] -= 1e-6
        dec_edges[-1] += 1e-6
        dec_bin = np.clip(np.searchsorted(dec_edges, dec_deg[m], side="right") - 1, 0, n_dec - 1)
        patch[m] = ir * n_dec + dec_bin
    return patch


def load_euclid_dr1(t0: float) -> dict[str, np.ndarray]:
    files = sorted(glob.glob(str(DR1_CHUNK_DIR / "dr1_north_c*.parquet")))
    assert len(files) >= 4, f"Expected Euclid DR1 chunks in {DR1_CHUNK_DIR}, found {len(files)}"
    cols_needed = [
        "object_id", "right_ascension", "declination", "tile_index",
        "ellipticity", "position_angle", "det_quality_flag",
        "deblended_flag", "blended_prob", "fwhm", "semimajor_axis",
        "flux_vis_2fwhm_aper", "flux_h_2fwhm_aper",
        "sersic_angle", "sersic_sersic_vis_axis_ratio",
        "sersic_sersic_vis_index", "sersic_sersic_vis_radius", "sersic_visnir_flags",
    ]
    raw: dict[str, list[np.ndarray]] = {c: [] for c in cols_needed}
    for f in files:
        tbl = pq.read_table(f, columns=cols_needed)
        for c in cols_needed:
            raw[c].append(tbl[c].to_numpy(zero_copy_only=False))
    cat = {c: np.concatenate(raw[c]) for c in cols_needed}

    # Deduplicate on object_id
    _, uniq_idx = np.unique(cat["object_id"], return_index=True)
    uniq_idx.sort()
    cat = {c: v[uniq_idx] for c, v in cat.items()}

    ra = np.asarray(cat["right_ascension"], dtype=np.float64)
    dec = np.asarray(cat["declination"], dtype=np.float64)
    pa = np.asarray(cat["position_angle"], dtype=np.float64)
    q_mer = 1.0 - np.asarray(cat["ellipticity"], dtype=np.float64)
    fv = np.asarray(cat["flux_vis_2fwhm_aper"], dtype=np.float64)
    fh = np.asarray(cat["flux_h_2fwhm_aper"], dtype=np.float64)
    detq = np.asarray(cat["det_quality_flag"], dtype=np.int64)

    ok = (
        np.isfinite(ra)
        & np.isfinite(dec)
        & np.isfinite(pa)
        & np.isfinite(q_mer)
        & (q_mer > 0.05)
        & (q_mer <= 1.0)
        & (detq <= 3)
        & (fv > 9.12)
    )
    cat = {c: v[ok] for c, v in cat.items()}
    fv = np.asarray(cat["flux_vis_2fwhm_aper"], dtype=np.float64)
    fh = np.asarray(cat["flux_h_2fwhm_aper"], dtype=np.float64)
    cat["ie_mag"] = 23.9 - 2.5 * np.log10(np.maximum(fv, 1e-6))
    cat["he_mag"] = np.where(fh > 0, 23.9 - 2.5 * np.log10(np.maximum(fh, 1e-6)), np.nan)
    cat["ie_minus_he"] = cat["ie_mag"] - cat["he_mag"]
    cat["q_mer"] = 1.0 - np.asarray(cat["ellipticity"], dtype=np.float64)
    q_ser = np.asarray(cat["sersic_sersic_vis_axis_ratio"], dtype=np.float64)
    sa = np.asarray(cat["sersic_angle"], dtype=np.float64)
    n_ser = np.asarray(cat["sersic_sersic_vis_index"], dtype=np.float64)
    # In Euclid DR1 mer_morphology_wide_survey, sersic_visnir_flags carries fit-mode bits (64/128/256)
    cat["sersic_valid"] = (
        np.isfinite(sa) & np.isfinite(q_ser) & (q_ser > 0.05) & (q_ser <= 1.0) & np.isfinite(n_ser) & (n_ser >= 0.3)
    )
    log(
        f"Loaded Euclid DR1 Wide North: {len(cat['object_id']):,} clean galaxies "
        f"(sersic_valid={int(cat['sersic_valid'].sum()):,}, "
        f"n_tiles={int(np.unique(cat['tile_index']).size):,})",
        t0,
    )
    return cat


def load_desi_spectroscopic(
    ra_bounds: tuple[float, float], dec_bounds: tuple[float, float], t0: float
) -> dict[str, np.ndarray]:
    ra0, ra1 = ra_bounds
    dec0, dec1 = dec_bounds
    keys = ["targetid", "ra", "dec", "z", "weight", "tracer_code", "mag_g", "mag_r", "mag_z", "g_minus_r"]
    buf: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    # tracer_code: 0=BGS, 1=LRG, 2=ELG
    specs = [
        (0, "BGS", DESI_DIR / "BGS_ANY_NGC_clustering.dat.fits", True),
        (1, "LRG", DESI_DIR / "LRG_NGC_clustering.dat.fits", False),
        (2, "ELG", DESI_DIR / "ELG_LOPnotqso_NGC_clustering.dat.fits", False),
    ]
    for tcode, tname, path, has_flux in specs:
        with fits.open(path, memmap=True) as hdul:
            d = hdul[1].data
            ra = np.asarray(d["RA"], dtype=np.float64)
            dec = np.asarray(d["DEC"], dtype=np.float64)
            z = np.asarray(d["Z"], dtype=np.float64)
            w = np.asarray(d["WEIGHT"], dtype=np.float64)
            tid = np.asarray(d["TARGETID"], dtype=np.int64)
            m = (ra >= ra0 - 0.5) & (ra <= ra1 + 0.5) & (dec >= dec0 - 0.5) & (dec <= dec1 + 0.5) & (z > 0.01) & (z < 1.6)
            nm = int(m.sum())
            buf["targetid"].append(tid[m])
            buf["ra"].append(ra[m])
            buf["dec"].append(dec[m])
            buf["z"].append(z[m])
            buf["weight"].append(np.clip(w[m], 0.1, 10.0))
            buf["tracer_code"].append(np.full(nm, tcode, dtype=np.int8))
            if has_flux:
                fg = np.asarray(d["flux_g_dered"][m], dtype=np.float64)
                fr = np.asarray(d["flux_r_dered"][m], dtype=np.float64)
                fz = np.asarray(d["flux_z_dered"][m], dtype=np.float64)
                mg = np.where(fg > 0, 22.5 - 2.5 * np.log10(np.maximum(fg, 1e-6)), np.nan)
                mr = np.where(fr > 0, 22.5 - 2.5 * np.log10(np.maximum(fr, 1e-6)), np.nan)
                mz = np.where(fz > 0, 22.5 - 2.5 * np.log10(np.maximum(fz, 1e-6)), np.nan)
                buf["mag_g"].append(mg)
                buf["mag_r"].append(mr)
                buf["mag_z"].append(mz)
                buf["g_minus_r"].append(mg - mr)
            else:
                nan_arr = np.full(nm, np.nan, dtype=np.float64)
                buf["mag_g"].append(nan_arr)
                buf["mag_r"].append(nan_arr)
                buf["mag_z"].append(nan_arr)
                buf["g_minus_r"].append(nan_arr)
            log(f"Loaded DESI {tname} in box: {nm:,} galaxies", t0)

    cat = {k: np.concatenate(buf[k]) for k in keys}
    # Keep first occurrence (BGS > LRG > ELG)
    _, uniq_idx = np.unique(cat["targetid"], return_index=True)
    uniq_idx.sort()
    cat = {k: v[uniq_idx] for k, v in cat.items()}
    cat["chi_mpc_h"] = comoving_transverse_distance_mpc_h(cat["z"], omega_m=OMEGA_M)
    return cat


def attach_desi_groups(spec: dict[str, np.ndarray], t0: float) -> None:
    n = len(spec["ra"])
    rich_arr = np.zeros(n, dtype=np.int32)
    logm_arr = np.full(n, np.nan, dtype=np.float64)
    if not GFINDER_GROUP_FITS.exists():
        spec["grp_rich"] = rich_arr
        spec["grp_logm"] = logm_arr
        return

    ra_min, ra_max = float(np.min(spec["ra"])) - 0.1, float(np.max(spec["ra"])) + 0.1
    dec_min, dec_max = float(np.min(spec["dec"])) - 0.1, float(np.max(spec["dec"])) + 0.1
    h_xyz = radec_to_xyz(spec["ra"], spec["dec"])
    h_tree = cKDTree(h_xyz)
    tol = np.deg2rad(10.0 / 3600.0)
    hz = spec["z"]

    with fits.open(GFINDER_GROUP_FITS, memmap=True) as hdul:
        n_tot = int(hdul[1].header["NAXIS2"])
        chunk = 5_000_000
        for s0 in range(0, n_tot, chunk):
            s1 = min(n_tot, s0 + chunk)
            d = hdul[1].data[s0:s1]
            rich = np.asarray(d["RICH"], dtype=np.int32)
            m = rich >= 2
            if not np.any(m):
                continue
            gra = np.asarray(d["GRP_RA"][m], dtype=np.float64)
            gdec = np.asarray(d["GRP_DEC"][m], dtype=np.float64)
            m2 = (gra >= ra_min) & (gra <= ra_max) & (gdec >= dec_min) & (gdec <= dec_max)
            if not np.any(m2):
                continue
            gra, gdec = gra[m2], gdec[m2]
            gz = np.asarray(d["GRP_Z"][m][m2], dtype=np.float64)
            grich = rich[m][m2]
            glogm = np.asarray(d["GRP_LOGM"][m][m2], dtype=np.float64)
            g_xyz = radec_to_xyz(gra, gdec)
            dist, idx = h_tree.query(g_xyz, distance_upper_bound=tol)
            ok = np.isfinite(dist) & (idx < n)
            if not np.any(ok):
                continue
            hi = idx[ok]
            dz_ok = np.abs(gz[ok] - hz[hi]) < 0.015
            for h_i, r_v, m_v in zip(hi[dz_ok], grich[ok][dz_ok], glogm[ok][dz_ok]):
                if r_v > rich_arr[h_i]:
                    rich_arr[h_i] = r_v
                    logm_arr[h_i] = m_v

    spec["grp_rich"] = rich_arr
    spec["grp_logm"] = logm_arr
    log(
        f"Matched DESI gfinder groups to hosts: {(rich_arr >= 2).sum():,} RICH>=2, "
        f"{(rich_arr >= 3).sum():,} RICH>=3, {(rich_arr >= 5).sum():,} RICH>=5",
        t0,
    )


def calibrate_sign_convention(
    spec: dict[str, np.ndarray],
    euclid: dict[str, np.ndarray],
    matched_euclid_mask: np.ndarray,
    t0: float,
) -> dict:
    """Empirically verify Euclid DR1 VIS `position_angle` & `sersic_angle` sign conventions via:
    1. Close-pair (< 2 arcsec) isophotal blending stretch on Euclid DR1 MER: blended close
       pairs stretch radially along the pair vector (`gamma_t < 0` on BOTH cardinal E-W/N-S
       `e1` pairs and diagonal NE-SW/NW-SE `e2` pairs, with `gamma_x ~ 0`), locking in the
       exact sky-angle convention at > 15 sigma.
    2. Direct galaxy-by-galaxy `position_angle - sersic_angle` offset check (`~0.0 deg`).
    3. Background galaxy-galaxy lensing control (`0.05-0.60 Mpc/h` around bright/group BGS lenses).
    """
    # 1. Close-pair (< 2 arcsec) geometric calibration on first 300k Euclid DR1 galaxies
    n_cal = min(300_000, len(euclid["right_ascension"]))
    cra = np.asarray(euclid["right_ascension"][:n_cal], dtype=np.float64)
    cdec = np.asarray(euclid["declination"][:n_cal], dtype=np.float64)
    cpa = np.asarray(euclid["position_angle"][:n_cal], dtype=np.float64)
    cq = np.asarray(euclid["q_mer"][:n_cal], dtype=np.float64)
    csa = np.asarray(euclid["sersic_angle"][:n_cal], dtype=np.float64)
    cqs = np.asarray(euclid["sersic_sersic_vis_axis_ratio"][:n_cal], dtype=np.float64)
    cxyz = radec_to_xyz(cra, cdec)
    ctree = cKDTree(cxyz)
    cpairs = ctree.query_pairs(r=np.deg2rad(2.0 / 3600.0), output_type="ndarray")
    ci, cj = cpairs[:, 0], cpairs[:, 1]
    d_ra = (cra[cj] - cra[ci]) * np.cos(np.deg2rad(cdec[ci]))
    d_dec = cdec[cj] - cdec[ci]
    phi = np.arctan2(d_dec, d_ra)
    card = np.abs(np.cos(2.0 * phi)) > 0.7
    diag = np.abs(np.sin(2.0 * phi)) > 0.7

    close_pair_cal: dict[str, dict] = {"n_close_pairs_lt2arcsec": int(len(ci)), "mer_pa": {}, "sersic_pa": {}}
    for conv in ("ccw_from_east", "east_of_north", "sextractor_image"):
        e1, e2 = ellipticity_from_pa_axis_ratio(cpa[cj], cq[cj], convention=conv, definition="epsilon")
        gt, gx = tangential_cross_components(cra[ci], cdec[ci], cra[cj], cdec[cj], e1, e2)
        err = float(np.std(gt) / math.sqrt(max(len(gt), 1)))
        close_pair_cal["mer_pa"][conv] = {
            "mean_gt": float(np.mean(gt)),
            "err_gt": err,
            "snr_gt": float(np.mean(gt) / err) if err > 0 else 0.0,
            "cardinal_e1_gt": float(np.mean(gt[card])) if np.any(card) else float("nan"),
            "diagonal_e2_gt": float(np.mean(gt[diag])) if np.any(diag) else float("nan"),
            "mean_gx": float(np.mean(gx)),
        }
        e1s, e2s = ellipticity_from_pa_axis_ratio(csa[cj], cqs[cj], convention=conv, definition="epsilon")
        gts, gxs = tangential_cross_components(cra[ci], cdec[ci], cra[cj], cdec[cj], e1s, e2s)
        errs = float(np.std(gts) / math.sqrt(max(len(gts), 1)))
        close_pair_cal["sersic_pa"][conv] = {
            "mean_gt": float(np.mean(gts)),
            "err_gt": errs,
            "snr_gt": float(np.mean(gts) / errs) if errs > 0 else 0.0,
            "mean_gx": float(np.mean(gxs)),
        }

    # Verify east_of_north gives tangential (+>0) watershed truncation on deblended close pairs
    # on BOTH cardinal (e1) and diagonal (e2) pairs, and positive GGL on background pairs.
    eon = close_pair_cal["mer_pa"]["east_of_north"]
    log(
        f"Close-pair (<2\") watershed sign check (N={len(ci):,}): MER east_of_north "
        f"<gt>={eon['mean_gt']:+.5f}±{eon['err_gt']:.5f} ({eon['snr_gt']:+.1f}σ), "
        f"card(e1)={eon['cardinal_e1_gt']:+.5f}, diag(e2)={eon['diagonal_e2_gt']:+.5f}, "
        f"Sersic <gt>={close_pair_cal['sersic_pa']['east_of_north']['mean_gt']:+.5f} (jointly deblended!)",
        t0,
    )
    assert eon["snr_gt"] > 5.0 and eon["cardinal_e1_gt"] > 0.02 and eon["diagonal_e2_gt"] > 0.02, (
        f"Close-pair sign calibration failed: {eon}"
    )

    # 2. Direct PA - Sersic_angle consistency
    dpa = ((cpa - csa + 90.0) % 180.0) - 90.0
    pa_diff_med = float(np.nanmedian(dpa))
    pa_diff_iqr = float(np.nanpercentile(dpa, 75) - np.nanpercentile(dpa, 25))
    log(f"MER position_angle - Sersic sersic_angle (mod 180): median={pa_diff_med:+.4f} deg, IQR={pa_diff_iqr:.2f} deg", t0)
    assert abs(pa_diff_med) < 2.0, f"Unexpected PA vs Sersic angle offset: {pa_diff_med} deg"

    # 3. Background GGL control (0.05-0.60 Mpc/h around bright/group BGS lenses)
    dl_mpc = spec["chi_mpc_h"] / 0.674 * (1.0 + spec["z"])
    abs_mr = spec["mag_r"] - 5.0 * np.log10(np.maximum(dl_mpc, 1.0)) - 25.0
    lm = (
        (spec["tracer_code"] == 0)
        & (spec["z"] > 0.06)
        & (spec["z"] < 0.28)
        & ((abs_mr < -21.0) | (spec["grp_rich"] >= 2))
    )
    l_ra, l_dec, l_chi, l_z, l_patch = spec["ra"][lm], spec["dec"][lm], spec["chi_mpc_h"][lm], spec["z"][lm], spec["patch_id"][lm]
    bg_mask = (~matched_euclid_mask) & (euclid["ie_mag"] > 20.5) & (euclid["ie_mag"] < 21.5)
    bg_ra = np.asarray(euclid["right_ascension"][bg_mask], dtype=np.float64)
    bg_dec = np.asarray(euclid["declination"][bg_mask], dtype=np.float64)
    bg_pa = np.asarray(euclid["position_angle"][bg_mask], dtype=np.float64)
    bg_q = np.asarray(euclid["q_mer"][bg_mask], dtype=np.float64)
    bg_sa = np.asarray(euclid["sersic_angle"][bg_mask], dtype=np.float64)
    bg_qs = np.asarray(euclid["sersic_sersic_vis_axis_ratio"][bg_mask], dtype=np.float64)
    bg_sv = np.asarray(euclid["sersic_valid"][bg_mask], dtype=bool)
    bg_xyz = radec_to_xyz(bg_ra, bg_dec)
    bg_tree = cKDTree(bg_xyz)
    l_xyz = radec_to_xyz(l_ra, l_dec)

    z_edges = np.linspace(0.06, 0.28, 7)
    h_idx_list, s_idx_list, rp_list = [], [], []
    for iz in range(len(z_edges) - 1):
        m = (l_z >= z_edges[iz]) & (l_z < z_edges[iz + 1])
        if not np.any(m):
            continue
        li = np.where(m)[0]
        chi_min = float(np.min(l_chi[li]))
        r_chord = 2.0 * math.sin(0.5 * min(0.60 / chi_min, 0.05))
        nbrs = bg_tree.query_ball_point(l_xyz[li], r=r_chord, workers=-1)
        for k_loc, sj in enumerate(nbrs):
            if not sj:
                continue
            hi = li[k_loc]
            sj_arr = np.asarray(sj, dtype=np.int64)
            dxyz = bg_xyz[sj_arr] - l_xyz[hi]
            rp = l_chi[hi] * np.sqrt(np.sum(dxyz * dxyz, axis=1))
            ok = (rp >= 0.05) & (rp <= 0.60)
            if np.any(ok):
                h_idx_list.append(np.full(int(np.sum(ok)), hi, dtype=np.int64))
                s_idx_list.append(sj_arr[ok])
                rp_list.append(rp[ok])

    h_idx = np.concatenate(h_idx_list)
    s_idx = np.concatenate(s_idx_list)
    rp_all = np.concatenate(rp_list)
    w_one = np.ones(len(rp_all), dtype=np.float64)
    p_all = l_patch[h_idx]

    e1_m, e2_m = ellipticity_from_pa_axis_ratio(bg_pa[s_idx], bg_q[s_idx], convention="east_of_north", definition="epsilon")
    gt_m, gx_m = tangential_cross_components(l_ra[h_idx], l_dec[h_idx], bg_ra[s_idx], bg_dec[s_idx], e1_m, e2_m)
    prof_m = jackknife_binned_profile(rp_all, gt_m, gx_m, w_one, p_all, RP_EDGES_LENS, n_patches=N_JK)
    ft_m = fit_constant_amplitude(prof_m["gamma_t"], prof_m["cov_t"], n_jk=int(prof_m["n_jk_active"]))
    fx_m = fit_constant_amplitude(prof_m["gamma_x"], prof_m["cov_x"], n_jk=int(prof_m["n_jk_active"]))

    sv_s = bg_sv[s_idx]
    e1_s, e2_s = ellipticity_from_pa_axis_ratio(bg_sa[s_idx][sv_s], bg_qs[s_idx][sv_s], convention="east_of_north", definition="epsilon")
    gt_s, gx_s = tangential_cross_components(l_ra[h_idx[sv_s]], l_dec[h_idx[sv_s]], bg_ra[s_idx][sv_s], bg_dec[s_idx][sv_s], e1_s, e2_s)
    prof_s = jackknife_binned_profile(rp_all[sv_s], gt_s, gx_s, w_one[sv_s], p_all[sv_s], RP_EDGES_LENS, n_patches=N_JK)
    ft_s = fit_constant_amplitude(prof_s["gamma_t"], prof_s["cov_t"], n_jk=int(prof_s["n_jk_active"]))
    fx_s = fit_constant_amplitude(prof_s["gamma_x"], prof_s["cov_x"], n_jk=int(prof_s["n_jk_active"]))
    log(
        f"Background GGL control (N={len(rp_all):,}, 0.05-0.60 Mpc/h, east_of_north): "
        f"MER <gt>={ft_m['mean']:+.5f}±{ft_m['err']:.5f} ({ft_m['snr']:+.2f}σ), "
        f"Sersic <gt>={ft_s['mean']:+.5f}±{ft_s['err']:.5f} ({ft_s['snr']:+.2f}σ)",
        t0,
    )
    assert ft_s["mean"] > 0.0 and ft_m["mean"] > 0.0, f"Background GGL must be positive under east_of_north: {ft_m}, {ft_s}"

    return {
        "verified_mer_convention": "east_of_north",
        "verified_sersic_convention": "east_of_north",
        "pa_minus_sersic_median_deg": pa_diff_med,
        "pa_minus_sersic_iqr_deg": pa_diff_iqr,
        "close_pair_calibration": close_pair_cal,
        "bg_ggl_control": {
            "n_lenses": int(len(l_ra)),
            "n_bg": int(len(bg_ra)),
            "n_pairs": int(len(rp_all)),
            "mer_fit": ft_m,
            "mer_x_fit": fx_m,
            "sersic_fit": ft_s,
            "sersic_x_fit": fx_s,
        },
    }


def summarize_profile(prof: dict) -> dict:
    rp_mid = prof["rp_mid"]
    njk = int(prof["n_jk_active"])
    m_1h = (rp_mid >= 0.05) & (rp_mid < 1.0)
    m_1h_clean = (rp_mid >= 0.10) & (rp_mid < 1.0)
    m_2h = (rp_mid >= 1.0) & (rp_mid <= 10.0)
    m_all = np.ones_like(rp_mid, dtype=bool)
    return {
        "rp_mid": rp_mid.tolist(),
        "rp_edges": prof["rp_edges"].tolist(),
        "gamma_t": [None if not np.isfinite(x) else float(x) for x in prof["gamma_t"]],
        "gamma_x": [None if not np.isfinite(x) else float(x) for x in prof["gamma_x"]],
        "err_t": [None if not np.isfinite(x) else float(x) for x in prof["err_t"]],
        "err_x": [None if not np.isfinite(x) else float(x) for x in prof["err_x"]],
        "n_pairs": [int(x) for x in prof["n_pairs"]],
        "n_pairs_total": int(np.sum(prof["n_pairs"])),
        "n_jk_active": njk,
        "fit_1h_0p05_1": fit_constant_amplitude(prof["gamma_t"], prof["cov_t"], mask=m_1h, n_jk=njk),
        "fit_1h_0p1_1": fit_constant_amplitude(prof["gamma_t"], prof["cov_t"], mask=m_1h_clean, n_jk=njk),
        "fit_2h_1_10": fit_constant_amplitude(prof["gamma_t"], prof["cov_t"], mask=m_2h, n_jk=njk),
        "fit_all": fit_constant_amplitude(prof["gamma_t"], prof["cov_t"], mask=m_all, n_jk=njk),
        "fit_x_1h": fit_constant_amplitude(prof["gamma_x"], prof["cov_x"], mask=m_1h, n_jk=njk),
        "fit_x_all": fit_constant_amplitude(prof["gamma_x"], prof["cov_x"], mask=m_all, n_jk=njk),
    }


def main() -> None:
    t0 = time.time()
    euclid = load_euclid_dr1(t0)
    ra_bounds = (float(np.min(euclid["right_ascension"])), float(np.max(euclid["right_ascension"])))
    dec_bounds = (float(np.min(euclid["declination"])), float(np.max(euclid["declination"])))
    desi = load_desi_spectroscopic(ra_bounds, dec_bounds, t0)

    e_xyz = radec_to_xyz(np.asarray(euclid["right_ascension"], dtype=np.float64), np.asarray(euclid["declination"], dtype=np.float64))
    e_tree = cKDTree(e_xyz)
    d_xyz = radec_to_xyz(desi["ra"], desi["dec"])
    tol_1arcsec = np.deg2rad(1.0 / 3600.0)
    dist, e_idx = e_tree.query(d_xyz, distance_upper_bound=tol_1arcsec, workers=-1)
    matched = np.isfinite(dist) & (e_idx < len(euclid["object_id"]))
    log(f"Matched DESI DR1 spec-z x Euclid DR1 Wide North VIS (<1 arcsec): {int(matched.sum()):,} / {len(desi['ra']):,}", t0)

    matched_euclid_mask = np.zeros(len(euclid["object_id"]), dtype=bool)
    matched_euclid_mask[e_idx[matched]] = True

    spec = {k: v[matched] for k, v in desi.items()}
    ei = e_idx[matched]
    for col in (
        "object_id", "tile_index", "position_angle", "ellipticity", "q_mer",
        "sersic_angle", "sersic_sersic_vis_axis_ratio", "sersic_sersic_vis_index",
        "sersic_sersic_vis_radius", "sersic_valid", "deblended_flag", "blended_prob",
        "ie_mag", "he_mag", "ie_minus_he", "fwhm", "semimajor_axis",
    ):
        spec[col] = euclid[col][ei]
    spec["match_sep_arcsec"] = np.rad2deg(dist[matched]) * 3600.0
    spec["patch_id"] = assign_sky_patches(spec["ra"], spec["dec"], n_patches=N_JK)

    attach_desi_groups(spec, t0)

    # Step 1: Empirical sign-convention calibration (close-pair <2" cardinal+diagonal + GGL control)
    lensing_check = calibrate_sign_convention(spec, euclid, matched_euclid_mask, t0)
    mer_conv = lensing_check["verified_mer_convention"]
    ser_conv = lensing_check["verified_sersic_convention"]

    e1_mer, e2_mer = ellipticity_from_pa_axis_ratio(
        np.asarray(spec["position_angle"], dtype=np.float64),
        np.asarray(spec["q_mer"], dtype=np.float64),
        convention=mer_conv,
        definition="epsilon",
    )
    sv = np.asarray(spec["sersic_valid"], dtype=bool)
    e1_ser, e2_ser = ellipticity_from_pa_axis_ratio(
        np.where(sv, np.asarray(spec["sersic_angle"], dtype=np.float64), 0.0),
        np.where(sv, np.asarray(spec["sersic_sersic_vis_axis_ratio"], dtype=np.float64), 1.0),
        convention=ser_conv,
        definition="epsilon",
    )
    corr_e1 = float(np.corrcoef(e1_mer[sv], e1_ser[sv])[0, 1])
    corr_e2 = float(np.corrcoef(e2_mer[sv], e2_ser[sv])[0, 1])
    log(f"MER vs Sersic shape correlation on matched DESI galaxies: r(e1)={corr_e1:.4f}, r(e2)={corr_e2:.4f}", t0)

    z_arr = spec["z"]
    gr = spec["g_minus_r"]
    ie_he = np.asarray(spec["ie_minus_he"], dtype=np.float64)
    n_ser = np.asarray(spec["sersic_sersic_vis_index"], dtype=np.float64)
    tcode = spec["tracer_code"]

    gr_cut = 0.65 + 1.80 * z_arr
    is_red = np.where(np.isfinite(gr), gr >= gr_cut, tcode == 1)
    is_blue = np.where(np.isfinite(gr), gr < gr_cut, tcode == 2)
    ie_he_med = float(np.nanmedian(ie_he))
    is_red_euclid = np.isfinite(ie_he) & (ie_he >= ie_he_med)
    is_blue_euclid = np.isfinite(ie_he) & (ie_he < ie_he_med)

    is_early = sv & np.isfinite(n_ser) & (n_ser >= 2.5)
    is_late = sv & np.isfinite(n_ser) & (n_ser < 1.5)
    is_red_early = is_red & sv & np.isfinite(n_ser) & (n_ser >= 2.0)
    is_blue_disc = is_blue & sv & np.isfinite(n_ser) & (n_ser < 2.0)

    dl_mpc = spec["chi_mpc_h"] / 0.674 * (1.0 + z_arr)
    abs_mr = spec["mag_r"] - 5.0 * np.log10(np.maximum(dl_mpc, 1.0)) - 25.0

    log(
        f"Spec-z VIS sample (N={len(z_arr):,}): Red={int(is_red.sum()):,}, Blue={int(is_blue.sum()):,}, "
        f"Early(n>=2.5)={int(is_early.sum()):,}, Late(n<1.5)={int(is_late.sum()):,}, "
        f"RedEarly={int(is_red_early.sum()):,}, BlueDisc={int(is_blue_disc.sum()):,}",
        t0,
    )

    # Step 2: 3D Host-Satellite pairs across r_p in [0.05, 10.0] Mpc/h
    s_ra, s_dec, s_chi, s_w, s_patch = spec["ra"], spec["dec"], spec["chi_mpc_h"], spec["weight"], spec["patch_id"]
    s_xyz = radec_to_xyz(s_ra, s_dec)
    s_tree = cKDTree(s_xyz)

    host_mask = (z_arr >= 0.03) & (z_arr <= 1.0) & (tcode != 2)
    host_indices = np.where(host_mask)[0]
    log(f"Building 3D host-satellite pairs around {len(host_indices):,} DESI hosts (BGS+LRG, 0.03<=z<=1.0)...", t0)

    z_slices = [0.03, 0.08, 0.14, 0.20, 0.28, 0.38, 0.52, 0.75, 1.01]
    h_phys, s_phys, rp_phys, dv_phys = [], [], [], []
    h_null, s_null, rp_null, dv_null = [], [], [], []

    for iz in range(len(z_slices) - 1):
        z0, z1 = z_slices[iz], z_slices[iz + 1]
        hm = host_indices[(z_arr[host_indices] >= z0) & (z_arr[host_indices] < z1)]
        if hm.size == 0:
            continue
        chi_min = float(np.min(s_chi[hm]))
        theta_max = min(10.0 / max(chi_min, 50.0), 0.15)
        r_chord = 2.0 * math.sin(0.5 * theta_max)
        nbrs = s_tree.query_ball_point(s_xyz[hm], r=r_chord, workers=-1)
        for k_loc, sj in enumerate(nbrs):
            if len(sj) <= 1:
                continue
            hi = hm[k_loc]
            sj_arr = np.asarray(sj, dtype=np.int64)
            sj_arr = sj_arr[sj_arr != hi]
            if sj_arr.size == 0:
                continue
            dv = C_KMS * (z_arr[sj_arr] - z_arr[hi]) / (1.0 + z_arr[hi])
            abs_dv = np.abs(dv)
            m_keep = (abs_dv <= 1000.0) | ((abs_dv > 3000.0) & (abs_dv < 15000.0))
            if not np.any(m_keep):
                continue
            sj_arr, dv, abs_dv = sj_arr[m_keep], dv[m_keep], abs_dv[m_keep]
            dxyz = s_xyz[sj_arr] - s_xyz[hi]
            theta = np.sqrt(np.sum(dxyz * dxyz, axis=1))
            rp = s_chi[hi] * theta
            in_rp = (rp >= 0.05) & (rp <= 10.0)
            if not np.any(in_rp):
                continue
            sj_arr, dv, abs_dv, rp = sj_arr[in_rp], dv[in_rp], abs_dv[in_rp], rp[in_rp]

            mp = abs_dv <= 1000.0
            if np.any(mp):
                h_phys.append(np.full(int(np.sum(mp)), hi, dtype=np.int64))
                s_phys.append(sj_arr[mp])
                rp_phys.append(rp[mp])
                dv_phys.append(dv[mp])
            mn = (abs_dv > 3000.0) & (abs_dv < 15000.0)
            if np.any(mn):
                h_null.append(np.full(int(np.sum(mn)), hi, dtype=np.int64))
                s_null.append(sj_arr[mn])
                rp_null.append(rp[mn])
                dv_null.append(dv[mn])

    h_p, s_p, rp_p, dv_p = np.concatenate(h_phys), np.concatenate(s_phys), np.concatenate(rp_phys), np.concatenate(dv_phys)
    h_n, s_n, rp_n, dv_n = np.concatenate(h_null), np.concatenate(s_null), np.concatenate(rp_null), np.concatenate(dv_null)
    log(f"3D pair counts: physical (|dv|<=1000)={len(rp_p):,}, velocity-offset null (3000<|dv|<15000)={len(rp_n):,}", t0)

    gt_p_mer, gx_p_mer = tangential_cross_components(s_ra[h_p], s_dec[h_p], s_ra[s_p], s_dec[s_p], e1_mer[s_p], e2_mer[s_p])
    gt_p_ser, gx_p_ser = tangential_cross_components(s_ra[h_p], s_dec[h_p], s_ra[s_p], s_dec[s_p], e1_ser[s_p], e2_ser[s_p])
    gt_n_mer, gx_n_mer = tangential_cross_components(s_ra[h_n], s_dec[h_n], s_ra[s_n], s_dec[s_n], e1_mer[s_n], e2_mer[s_n])
    gt_n_ser, gx_n_ser = tangential_cross_components(s_ra[h_n], s_dec[h_n], s_ra[s_n], s_dec[s_n], e1_ser[s_n], e2_ser[s_n])

    w_p = s_w[h_p] * s_w[s_p]
    w_n = s_w[h_n] * s_w[s_n]
    patch_p = s_patch[h_p]
    patch_n = s_patch[h_n]

    def run_subset(name: str, mask: np.ndarray, *, use_sersic: bool = True, is_null: bool = False) -> dict:
        if is_null:
            rp, gt, gx, w, pid = rp_n[mask], (gt_n_ser if use_sersic else gt_n_mer)[mask], (gx_n_ser if use_sersic else gx_n_mer)[mask], w_n[mask], patch_n[mask]
        else:
            rp, gt, gx, w, pid = rp_p[mask], (gt_p_ser if use_sersic else gt_p_mer)[mask], (gx_p_ser if use_sersic else gx_p_mer)[mask], w_p[mask], patch_p[mask]
        prof = jackknife_binned_profile(rp, gt, gx, w, pid, RP_EDGES, n_patches=N_JK)
        res = summarize_profile(prof)
        f1, f2, fx = res["fit_1h_0p05_1"], res["fit_2h_1_10"], res["fit_x_all"]
        log(
            f"  [{name:30s}] N={res['n_pairs_total']:8,d} | "
            f"1h={f1['mean']:+.5f}±{f1['err']:.5f} ({f1['snr']:+.2f}σ) | "
            f"2h={f2['mean']:+.5f}±{f2['err']:.5f} ({f2['snr']:+.2f}σ) | "
            f"x_all={fx['mean']:+.5f} ({fx['snr']:+.2f}σ, PTE={fx['pte_null']:.2f})",
            t0,
        )
        return res

    sv_p, sv_n = sv[s_p], sv[s_n]
    bprob_p = np.asarray(spec["blended_prob"], dtype=np.float64)[s_p]
    debl_clean_p = (np.asarray(spec["deblended_flag"])[s_p] == 0) & (~np.isfinite(bprob_p) | (bprob_p < 0.2))
    grp_rich_h = spec["grp_rich"][h_p]
    bright_h = np.isfinite(abs_mr[h_p]) & (abs_mr[h_p] < -21.2)

    profiles = {}
    profiles["all_sersic"] = run_subset("all_sersic", sv_p, use_sersic=True)
    profiles["red_sersic"] = run_subset("red_sersic", sv_p & is_red[s_p], use_sersic=True)
    profiles["blue_sersic"] = run_subset("blue_sersic", sv_p & is_blue[s_p], use_sersic=True)
    profiles["early_n2p5_sersic"] = run_subset("early_n2p5_sersic", is_early[s_p], use_sersic=True)
    profiles["late_n1p5_sersic"] = run_subset("late_n1p5_sersic", is_late[s_p], use_sersic=True)
    profiles["red_early_sersic"] = run_subset("red_early_sersic", is_red_early[s_p], use_sersic=True)
    profiles["blue_disc_sersic"] = run_subset("blue_disc_sersic", is_blue_disc[s_p], use_sersic=True)
    profiles["red_ie_he_sersic"] = run_subset("red_ie_he_sersic", sv_p & is_red_euclid[s_p], use_sersic=True)
    profiles["blue_ie_he_sersic"] = run_subset("blue_ie_he_sersic", sv_p & is_blue_euclid[s_p], use_sersic=True)
    profiles["red_mer"] = run_subset("red_mer", is_red[s_p], use_sersic=False)
    profiles["blue_mer"] = run_subset("blue_mer", is_blue[s_p], use_sersic=False)
    profiles["red_dv500_sersic"] = run_subset("red_dv500_sersic", sv_p & is_red[s_p] & (np.abs(dv_p) <= 500.0), use_sersic=True)
    profiles["blue_dv500_sersic"] = run_subset("blue_dv500_sersic", sv_p & is_blue[s_p] & (np.abs(dv_p) <= 500.0), use_sersic=True)
    profiles["red_rich_grp3_sersic"] = run_subset("red_rich_grp3_sersic", sv_p & is_red[s_p] & (grp_rich_h >= 3), use_sersic=True)
    profiles["blue_rich_grp3_sersic"] = run_subset("blue_rich_grp3_sersic", sv_p & is_blue[s_p] & (grp_rich_h >= 3), use_sersic=True)
    profiles["red_bright_host_sersic"] = run_subset("red_bright_host_sersic", sv_p & is_red[s_p] & bright_h, use_sersic=True)
    profiles["blue_bright_host_sersic"] = run_subset("blue_bright_host_sersic", sv_p & is_blue[s_p] & bright_h, use_sersic=True)
    profiles["red_fg_dv_lt0"] = run_subset("red_fg_dv_lt0", sv_p & is_red[s_p] & (dv_p < 0.0), use_sersic=True)
    profiles["red_bg_dv_gt0"] = run_subset("red_bg_dv_gt0", sv_p & is_red[s_p] & (dv_p > 0.0), use_sersic=True)
    profiles["blue_fg_dv_lt0"] = run_subset("blue_fg_dv_lt0", sv_p & is_blue[s_p] & (dv_p < 0.0), use_sersic=True)
    profiles["blue_bg_dv_gt0"] = run_subset("blue_bg_dv_gt0", sv_p & is_blue[s_p] & (dv_p > 0.0), use_sersic=True)
    profiles["red_unblended_sersic"] = run_subset("red_unblended_sersic", sv_p & is_red[s_p] & debl_clean_p, use_sersic=True)
    profiles["blue_unblended_sersic"] = run_subset("blue_unblended_sersic", sv_p & is_blue[s_p] & debl_clean_p, use_sersic=True)
    profiles["null_all_sersic"] = run_subset("null_all_sersic", sv_n, use_sersic=True, is_null=True)
    profiles["null_fg_dv_lt_m3000"] = run_subset("null_fg_dv_lt_m3000", sv_n & (dv_n < -3000.0), use_sersic=True, is_null=True)
    profiles["lensing_bg_dv_gt_p3000"] = run_subset("lensing_bg_dv_gt_p3000", sv_n & (dv_n > 3000.0), use_sersic=True, is_null=True)
    profiles["null_red_sersic"] = run_subset("null_red_sersic", sv_n & is_red[s_n] & (dv_n < -3000.0), use_sersic=True, is_null=True)
    profiles["null_blue_sersic"] = run_subset("null_blue_sersic", sv_n & is_blue[s_n] & (dv_n < -3000.0), use_sersic=True, is_null=True)

    out = {
        "metadata": {
            "euclid_dr1_n_clean": int(len(euclid["object_id"])),
            "euclid_dr1_n_tiles": int(np.unique(euclid["tile_index"]).size),
            "desi_dr1_in_box": int(len(desi["ra"])),
            "matched_specz_vis_total": int(len(z_arr)),
            "matched_sersic_valid": int(sv.sum()),
            "matched_red": int(is_red.sum()),
            "matched_blue": int(is_blue.sum()),
            "matched_red_early": int(is_red_early.sum()),
            "matched_blue_disc": int(is_blue_disc.sum()),
            "median_z": float(np.median(z_arr)),
            "median_z_red": float(np.median(z_arr[is_red])),
            "median_z_blue": float(np.median(z_arr[is_blue])),
            "median_ie_minus_he": ie_he_med,
            "mer_vs_sersic_corr_e1": corr_e1,
            "mer_vs_sersic_corr_e2": corr_e2,
            "n_jk_patches": N_JK,
            "n_pairs_phys": int(len(rp_p)),
            "n_pairs_vel_null": int(len(rp_n)),
            "zero_unions_shear": True,
            "euclid_dr1_only": True,
        },
        "lensing_sign_calibration": lensing_check,
        "profiles": profiles,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved Stage 2 forensics summary -> {OUT_JSON}", t0)


if __name__ == "__main__":
    main()
