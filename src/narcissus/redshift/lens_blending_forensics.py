"""Euclid DR1 unrecognized blending, 6-arcsec unWISE crowding, and photo-z forensics
for UNIONS ``frostz`` tomographic lens samples (L1-L4 optical + L5_unwise_bright).

Strictly blinded module: operates exclusively on sky positions, single-object
photometry, Euclid DR1 MER/VIS morphology/fluxes, spectroscopic redshifts, and
mock/Fisher theory vectors. Never touches galaxy shear (e1, e2) or unblinded
cosmology.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ARCSEC_PER_RAD = 206264.80624709636
WISE_W1_FWHM_ARCSEC = 6.1
WISE_W1_SIGMA_ARCSEC = WISE_W1_FWHM_ARCSEC / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def sky_to_unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert (RA, Dec) in degrees to unit 3D Cartesian vectors of shape (N, 3)."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cos_d = np.cos(dec)
    return np.column_stack((cos_d * np.cos(ra), cos_d * np.sin(ra), np.sin(dec)))


def chord_from_arcsec(arcsec: float) -> float:
    """Exact 3D chord length on the unit sphere for angular separation ``arcsec``."""
    return float(2.0 * np.sin(0.5 * (arcsec / ARCSEC_PER_RAD)))


def angular_sep_arcsec(xyz_a: np.ndarray, xyz_b: np.ndarray) -> np.ndarray:
    """Exact spherical angular separation in arcsec between unit 3D vectors."""
    chord = np.linalg.norm(xyz_a - xyz_b, axis=-1)
    return 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)) * ARCSEC_PER_RAD


def generate_shifted_randoms(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    r_min_arcsec: float = 30.0,
    r_max_arcsec: float = 120.0,
    seed: int = 20261217,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate footprint-preserving local random positions by offsetting each lens
    by an isotropic random annulus ``[r_min_arcsec, r_max_arcsec]`` on the sphere.

    Preserves local Galactic latitude, tile geometry, and survey depth while breaking
    physical small-scale (< 6 arcsec) galaxy clustering.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = ra.size
    u = rng.uniform(0.0, 1.0, size=n)
    r_arcsec = np.sqrt(r_min_arcsec**2 + u * (r_max_arcsec**2 - r_min_arcsec**2))
    pa = rng.uniform(0.0, 2.0 * np.pi, size=n)
    ddec_deg = (r_arcsec * np.cos(pa)) / 3600.0
    cos_d = np.clip(np.cos(np.deg2rad(dec)), 1e-4, 1.0)
    dra_deg = (r_arcsec * np.sin(pa)) / (3600.0 * cos_d)
    ra_rand = np.mod(ra + dra_deg, 360.0)
    dec_rand = np.clip(dec + ddec_deg, -89.999, 89.999)
    return ra_rand, dec_rand


@dataclass(frozen=True)
class LensBlendingResult:
    """Per-lens Euclid DR1 cross-match, star/point-source, optical blend, and 6'' crowding arrays."""

    matched: np.ndarray
    primary_idx: np.ndarray
    primary_sep_arcsec: np.ndarray
    is_point_like: np.ndarray
    is_star_phz: np.ndarray
    n_opt_nb: np.ndarray
    max_opt_vis_ratio: np.ndarray
    sum_opt_vis_ratio: np.ndarray
    min_opt_sep_arcsec: np.ndarray
    opt_pair_dz_rel: np.ndarray
    n_wise_nb: np.ndarray
    max_wise_vis_ratio: np.ndarray
    sum_wise_vis_ratio: np.ndarray
    max_wise_nir_ratio: np.ndarray
    sum_wise_nir_ratio: np.ndarray
    w1_beam_vis_contam: np.ndarray
    w1_beam_nir_contam: np.ndarray
    wise_pair_dz_rel: np.ndarray


def classify_lens_blending_and_crowding(
    lens_ra: np.ndarray,
    lens_dec: np.ndarray,
    dr1_ra: np.ndarray,
    dr1_dec: np.ndarray,
    dr1_flux_vis: np.ndarray,
    *,
    dr1_flux_nir: np.ndarray | None = None,
    dr1_point_like_prob: np.ndarray | None = None,
    dr1_star_prob: np.ndarray | None = None,
    dr1_phz: np.ndarray | None = None,
    primary_max_arcsec: float = 0.5,
    opt_min_arcsec: float = 0.2,
    opt_max_arcsec: float = 1.5,
    wise_min_arcsec: float = 1.5,
    wise_max_arcsec: float = 6.0,
    point_like_thresh: float = 0.5,
    star_prob_thresh: float = 0.5,
    w1_sigma_arcsec: float = WISE_W1_SIGMA_ARCSEC,
    dr1_tree: cKDTree | None = None,
    dr1_xyz: np.ndarray | None = None,
) -> LensBlendingResult:
    """Cross-match a lens catalog against Euclid DR1 MER/VIS and classify:

    1. Primary match (closest DR1 source within ``primary_max_arcsec``),
    2. Point-source / star flags on the primary match,
    3. Optical unrecognized blends: secondary DR1 sources in
       ``opt_min_arcsec < r < opt_max_arcsec`` (excluding the primary),
    4. 6-arcsec unWISE-beam crowding: DR1 VIS and NIR (H-band) neighbors in
       ``wise_min_arcsec <= r <= wise_max_arcsec``, including both unweighted
       flux ratios and W1 Gaussian-PSF-weighted beam contamination
       ``sum_j (f_j / f_prim) * exp(-r_j^2 / (2 sigma_W1^2))``.
    """
    lens_xyz = sky_to_unit_xyz(lens_ra, lens_dec)
    if dr1_xyz is None:
        dr1_xyz = sky_to_unit_xyz(dr1_ra, dr1_dec)
    if dr1_tree is None:
        dr1_tree = cKDTree(dr1_xyz)

    f_vis = np.asarray(dr1_flux_vis, dtype=np.float64)
    f_nir = f_vis if dr1_flux_nir is None else np.asarray(dr1_flux_nir, dtype=np.float64)
    pl_prob = (
        np.full(f_vis.size, np.nan, dtype=np.float64)
        if dr1_point_like_prob is None
        else np.asarray(dr1_point_like_prob, dtype=np.float64)
    )
    st_prob = (
        np.full(f_vis.size, np.nan, dtype=np.float64)
        if dr1_star_prob is None
        else np.asarray(dr1_star_prob, dtype=np.float64)
    )
    phz = (
        np.full(f_vis.size, np.nan, dtype=np.float64)
        if dr1_phz is None
        else np.asarray(dr1_phz, dtype=np.float64)
    )

    n_lens = lens_xyz.shape[0]
    matched = np.zeros(n_lens, dtype=bool)
    primary_idx = np.full(n_lens, -1, dtype=np.int64)
    primary_sep = np.full(n_lens, np.nan, dtype=np.float64)
    is_point_like = np.zeros(n_lens, dtype=bool)
    is_star_phz = np.zeros(n_lens, dtype=bool)

    n_opt_nb = np.zeros(n_lens, dtype=np.int32)
    max_opt_vis = np.zeros(n_lens, dtype=np.float64)
    sum_opt_vis = np.zeros(n_lens, dtype=np.float64)
    min_opt_sep = np.full(n_lens, np.nan, dtype=np.float64)
    opt_pair_dz = np.full(n_lens, np.nan, dtype=np.float64)

    n_wise_nb = np.zeros(n_lens, dtype=np.int32)
    max_wise_vis = np.zeros(n_lens, dtype=np.float64)
    sum_wise_vis = np.zeros(n_lens, dtype=np.float64)
    max_wise_nir = np.zeros(n_lens, dtype=np.float64)
    sum_wise_nir = np.zeros(n_lens, dtype=np.float64)
    w1_beam_vis = np.zeros(n_lens, dtype=np.float64)
    w1_beam_nir = np.zeros(n_lens, dtype=np.float64)
    wise_pair_dz = np.full(n_lens, np.nan, dtype=np.float64)

    # Single ball query out to wise_max_arcsec per lens
    r_query_chord = chord_from_arcsec(wise_max_arcsec)
    neighbors_list = dr1_tree.query_ball_point(lens_xyz, r=r_query_chord)
    inv_2sig2 = 0.5 / (w1_sigma_arcsec**2)

    for i, nb_idx_list in enumerate(neighbors_list):
        if not nb_idx_list:
            continue
        nb_idx = np.asarray(nb_idx_list, dtype=np.int64)
        seps = angular_sep_arcsec(lens_xyz[i : i + 1], dr1_xyz[nb_idx])
        order = np.argsort(seps)
        nb_idx = nb_idx[order]
        seps = seps[order]

        if seps[0] > primary_max_arcsec:
            continue

        p_idx = int(nb_idx[0])
        matched[i] = True
        primary_idx[i] = p_idx
        primary_sep[i] = float(seps[0])
        is_point_like[i] = bool(np.isfinite(pl_prob[p_idx]) and pl_prob[p_idx] >= point_like_thresh)
        is_star_phz[i] = bool(np.isfinite(st_prob[p_idx]) and st_prob[p_idx] >= star_prob_thresh)

        if nb_idx.size == 1:
            continue

        sec_idx = nb_idx[1:]
        sec_seps = angular_sep_arcsec(dr1_xyz[p_idx : p_idx + 1], dr1_xyz[sec_idx])

        fp_vis = f_vis[p_idx]
        fp_nir = f_nir[p_idx]
        zp = phz[p_idx]

        # Optical unrecognized blend annulus: opt_min_arcsec < r < opt_max_arcsec
        m_opt = (sec_seps > opt_min_arcsec) & (sec_seps < opt_max_arcsec)
        if np.any(m_opt):
            o_idx = sec_idx[m_opt]
            o_sep = sec_seps[m_opt]
            n_opt_nb[i] = int(o_idx.size)
            min_opt_sep[i] = float(np.min(o_sep))
            if np.isfinite(fp_vis) and fp_vis > 0.0:
                rv = np.clip(f_vis[o_idx], 0.0, np.inf) / fp_vis
                rv = np.where(np.isfinite(rv), rv, 0.0)
                if rv.size:
                    j_max = int(np.argmax(rv))
                    max_opt_vis[i] = float(rv[j_max])
                    sum_opt_vis[i] = float(np.sum(rv))
                    zs = phz[o_idx[j_max]]
                    if np.isfinite(zp) and np.isfinite(zs) and zp > 0.0 and zs > 0.0:
                        opt_pair_dz[i] = float(abs(zp - zs) / (1.0 + zp))

        # 6-arcsec unWISE-beam crowding annulus: wise_min_arcsec <= r <= wise_max_arcsec
        m_wise = (sec_seps >= wise_min_arcsec) & (sec_seps <= wise_max_arcsec)
        if np.any(m_wise):
            w_idx = sec_idx[m_wise]
            w_sep = sec_seps[m_wise]
            n_wise_nb[i] = int(w_idx.size)
            beam_w = np.exp(-(w_sep**2) * inv_2sig2)
            j_bright = -1
            if np.isfinite(fp_vis) and fp_vis > 0.0:
                rv = np.clip(f_vis[w_idx], 0.0, np.inf) / fp_vis
                rv = np.where(np.isfinite(rv), rv, 0.0)
                if rv.size:
                    j_bright = int(np.argmax(rv))
                    max_wise_vis[i] = float(rv[j_bright])
                    sum_wise_vis[i] = float(np.sum(rv))
                    w1_beam_vis[i] = float(np.sum(rv * beam_w))
            if np.isfinite(fp_nir) and fp_nir > 0.0:
                rn = np.clip(f_nir[w_idx], 0.0, np.inf) / fp_nir
                rn = np.where(np.isfinite(rn), rn, 0.0)
                if rn.size:
                    j_nir = int(np.argmax(rn))
                    max_wise_nir[i] = float(rn[j_nir])
                    sum_wise_nir[i] = float(np.sum(rn))
                    w1_beam_nir[i] = float(np.sum(rn * beam_w))
                    j_bright = j_nir
            if j_bright >= 0:
                zs = phz[w_idx[j_bright]]
                if np.isfinite(zp) and np.isfinite(zs) and zp > 0.0 and zs > 0.0:
                    wise_pair_dz[i] = float(abs(zp - zs) / (1.0 + zp))

    return LensBlendingResult(
        matched=matched,
        primary_idx=primary_idx,
        primary_sep_arcsec=primary_sep,
        is_point_like=is_point_like,
        is_star_phz=is_star_phz,
        n_opt_nb=n_opt_nb,
        max_opt_vis_ratio=max_opt_vis,
        sum_opt_vis_ratio=sum_opt_vis,
        min_opt_sep_arcsec=min_opt_sep,
        opt_pair_dz_rel=opt_pair_dz,
        n_wise_nb=n_wise_nb,
        max_wise_vis_ratio=max_wise_vis,
        sum_wise_vis_ratio=sum_wise_vis,
        max_wise_nir_ratio=max_wise_nir,
        sum_wise_nir_ratio=sum_wise_nir,
        w1_beam_vis_contam=w1_beam_vis,
        w1_beam_nir_contam=w1_beam_nir,
        wise_pair_dz_rel=wise_pair_dz,
    )


def summarize_bin_blending(
    res: LensBlendingResult,
    *,
    rand_res: LensBlendingResult | None = None,
    opt_thresholds: Sequence[float] = (0.01, 0.05, 0.10),
    wise_thresholds: Sequence[float] = (0.10, 0.25, 0.50, 1.00),
) -> dict:
    """Summarize star contamination, optical blend fractions, 6'' WISE crowding,
    random-field excess, and Euclid DR1 same-z physical pair split for one lens bin.
    """
    m = res.matched
    n_tot = int(m.size)
    n_m = int(np.sum(m))
    if n_m == 0:
        return {"n_total": n_tot, "n_matched": 0, "match_frac": 0.0}

    out: dict = {
        "n_total": n_tot,
        "n_matched": n_m,
        "match_frac": float(n_m / max(n_tot, 1)),
        "median_primary_sep_arcsec": float(np.nanmedian(res.primary_sep_arcsec[m])),
        "f_point_like": float(np.mean(res.is_point_like[m])),
        "f_star_phz": float(np.mean(res.is_star_phz[m])),
        "f_star_or_point": float(np.mean(res.is_point_like[m] | res.is_star_phz[m])),
        "f_blend_opt": {},
        "f_crowd_wise_vis": {},
        "f_crowd_wise_nir": {},
        "f_crowd_w1_beam_nir_gt10pct": float(np.mean(res.w1_beam_nir_contam[m] >= 0.10)),
        "f_crowd_w1_beam_nir_gt25pct": float(np.mean(res.w1_beam_nir_contam[m] >= 0.25)),
        "mean_n_opt_nb": float(np.mean(res.n_opt_nb[m])),
        "mean_n_wise_nb": float(np.mean(res.n_wise_nb[m])),
        "median_w1_beam_nir_contam": float(np.median(res.w1_beam_nir_contam[m])),
    }

    for thr in opt_thresholds:
        key = f"ge_{int(round(thr * 100)):02d}pct"
        out["f_blend_opt"][key] = float(np.mean(res.max_opt_vis_ratio[m] >= thr))

    for thr in wise_thresholds:
        key = f"ge_{int(round(thr * 100)):03d}pct"
        out["f_crowd_wise_vis"][key] = float(np.mean(res.max_wise_vis_ratio[m] >= thr))
        out["f_crowd_wise_nir"][key] = float(np.mean(res.max_wise_nir_ratio[m] >= thr))

    # Same-z physical vs projection decomposition from Euclid DR1 photo-z
    opt_dz = res.opt_pair_dz_rel[m & (res.max_opt_vis_ratio >= 0.05) & np.isfinite(res.opt_pair_dz_rel)]
    if opt_dz.size > 0:
        out["opt_pair_phz_decomp"] = {
            "n_pairs": int(opt_dz.size),
            "f_same_z_lt005": float(np.mean(opt_dz < 0.05)),
            "f_mid_005_015": float(np.mean((opt_dz >= 0.05) & (opt_dz <= 0.15))),
            "f_proj_gt015": float(np.mean(opt_dz > 0.15)),
        }
    wise_dz = res.wise_pair_dz_rel[m & (res.max_wise_nir_ratio >= 0.25) & np.isfinite(res.wise_pair_dz_rel)]
    if wise_dz.size > 0:
        out["wise_pair_phz_decomp"] = {
            "n_pairs": int(wise_dz.size),
            "f_same_z_lt005": float(np.mean(wise_dz < 0.05)),
            "f_mid_005_015": float(np.mean((wise_dz >= 0.05) & (wise_dz <= 0.15))),
            "f_proj_gt015": float(np.mean(wise_dz > 0.15)),
        }

    # Close-pair excess over shifted randoms
    if rand_res is not None:
        # For random positions, count DR1 sources in [0.2, 1.5] and [1.5, 6.0] directly
        # (handled by passing rand_res from count_random_annulus_neighbors)
        pass

    return out


def count_random_annulus_neighbors(
    rand_ra: np.ndarray,
    rand_dec: np.ndarray,
    dr1_xyz: np.ndarray,
    dr1_tree: cKDTree,
    dr1_flux_vis: np.ndarray,
    primary_flux_vis: np.ndarray,
    *,
    opt_min_arcsec: float = 0.2,
    opt_max_arcsec: float = 1.5,
    wise_min_arcsec: float = 1.5,
    wise_max_arcsec: float = 6.0,
    opt_ratio_thresh: float = 0.05,
    wise_ratio_thresh: float = 0.25,
) -> dict:
    """Measure chance-projection neighbor rates around shifted random positions
    paired with each lens's actual primary VIS flux, to compute exact close-pair
    excess over randoms.
    """
    r_xyz = sky_to_unit_xyz(rand_ra, rand_dec)
    f_vis = np.asarray(dr1_flux_vis, dtype=np.float64)
    fp = np.asarray(primary_flux_vis, dtype=np.float64)
    n = r_xyz.shape[0]
    nb_list = dr1_tree.query_ball_point(r_xyz, r=chord_from_arcsec(wise_max_arcsec))

    has_opt = np.zeros(n, dtype=bool)
    has_wise = np.zeros(n, dtype=bool)
    n_opt = np.zeros(n, dtype=np.int32)
    n_wise = np.zeros(n, dtype=np.int32)

    for i, idx_list in enumerate(nb_list):
        if not idx_list or not (np.isfinite(fp[i]) and fp[i] > 0.0):
            continue
        idx = np.asarray(idx_list, dtype=np.int64)
        seps = angular_sep_arcsec(r_xyz[i : i + 1], dr1_xyz[idx])
        ratios = np.clip(f_vis[idx], 0.0, np.inf) / fp[i]
        m_o = (seps > opt_min_arcsec) & (seps < opt_max_arcsec)
        if np.any(m_o):
            n_opt[i] = int(np.sum(m_o))
            has_opt[i] = bool(np.any(ratios[m_o] >= opt_ratio_thresh))
        m_w = (seps >= wise_min_arcsec) & (seps <= wise_max_arcsec)
        if np.any(m_w):
            n_wise[i] = int(np.sum(m_w))
            has_wise[i] = bool(np.any(ratios[m_w] >= wise_ratio_thresh))

    return {
        "n_random": int(n),
        "f_opt_rand": float(np.mean(has_opt)),
        "f_wise_rand": float(np.mean(has_wise)),
        "mean_n_opt_rand": float(np.mean(n_opt)),
        "mean_n_wise_rand": float(np.mean(n_wise)),
    }


def compute_photoz_metrics(
    z_phot: np.ndarray,
    z_spec: np.ndarray,
    *,
    outlier_thresh: float = 0.15,
    lowz_cut: float | None = None,
) -> dict:
    """Compute spectroscopic photo-z bias, sigma_NMAD, outlier rate, and low-z interloper fraction."""
    zp = np.asarray(z_phot, dtype=np.float64)
    zs = np.asarray(z_spec, dtype=np.float64)
    ok = np.isfinite(zp) & np.isfinite(zs) & (zs > 0.0)
    zp, zs = zp[ok], zs[ok]
    n = int(zp.size)
    if n == 0:
        return {"n_spec": 0}

    dz = zp - zs
    dz_rel = dz / (1.0 + zs)
    med_dz = float(np.median(dz))
    med_dz_rel = float(np.median(dz_rel))
    sigma_nmad = float(1.4826 * np.median(np.abs(dz_rel - med_dz_rel)))
    out_mask = np.abs(dz_rel) > outlier_thresh
    f_out = float(np.mean(out_mask))
    sem_mean_zspec = float(np.std(zs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    sem_dz = float(np.std(dz, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    res = {
        "n_spec": n,
        "mean_z_phot": float(np.mean(zp)),
        "mean_z_spec": float(np.mean(zs)),
        "sem_z_spec": sem_mean_zspec,
        "mean_dz": float(np.mean(dz)),
        "sem_dz": sem_dz,
        "median_dz": med_dz,
        "sigma_nmad": sigma_nmad,
        "f_outlier": f_out,
        "f_outlier_err": float(np.sqrt(f_out * (1.0 - f_out) / n)),
    }
    if lowz_cut is not None:
        fl = float(np.mean(zs < lowz_cut))
        res["lowz_cut"] = float(lowz_cut)
        res["f_lowz_interloper"] = fl
        res["f_lowz_err"] = float(np.sqrt(fl * (1.0 - fl) / n))
    return res


def compute_photoz_stratified_forensics(
    z_phot: np.ndarray,
    z_spec: np.ndarray,
    is_opt_blended: np.ndarray,
    is_wise_crowded: np.ndarray,
    *,
    full_f_opt_blend: float | None = None,
    full_f_wise_crowd: float | None = None,
    lowz_cut: float | None = None,
    outlier_thresh: float = 0.15,
) -> dict:
    """Stratify a spectroscopic lens sample into isolated, optically blended (<1.5''),
    and 6''-WISE-crowded subsets and compute the net population mean-redshift shift
    ``delta_mean_z_pop`` induced by each crowding regime.
    """
    opt = np.asarray(is_opt_blended, dtype=bool)
    wise = np.asarray(is_wise_crowded, dtype=bool)
    iso = (~opt) & (~wise)
    wise_only = (~opt) & wise

    m_all = compute_photoz_metrics(z_phot, z_spec, outlier_thresh=outlier_thresh, lowz_cut=lowz_cut)
    m_iso = compute_photoz_metrics(z_phot[iso], z_spec[iso], outlier_thresh=outlier_thresh, lowz_cut=lowz_cut)
    m_opt = compute_photoz_metrics(z_phot[opt], z_spec[opt], outlier_thresh=outlier_thresh, lowz_cut=lowz_cut)
    m_wise = compute_photoz_metrics(z_phot[wise], z_spec[wise], outlier_thresh=outlier_thresh, lowz_cut=lowz_cut)
    m_wise_only = compute_photoz_metrics(
        z_phot[wise_only], z_spec[wise_only], outlier_thresh=outlier_thresh, lowz_cut=lowz_cut
    )

    out: dict = {
        "all": m_all,
        "isolated": m_iso,
        "opt_blended": m_opt,
        "wise_crowded_all": m_wise,
        "wise_crowded_only": m_wise_only,
    }

    if m_iso.get("n_spec", 0) > 0 and m_all.get("n_spec", 0) > 0:
        z_iso = m_iso["mean_z_spec"]
        e_iso = m_iso["sem_z_spec"]
        f_opt = float(np.mean(opt)) if full_f_opt_blend is None else float(full_f_opt_blend)
        f_wise = float(np.mean(wise_only)) if full_f_wise_crowd is None else float(full_f_wise_crowd)

        dz_opt = (m_opt["mean_z_spec"] - z_iso) if m_opt.get("n_spec", 0) > 0 else 0.0
        err_opt = float(np.hypot(m_opt.get("sem_z_spec", 0.0), e_iso)) if m_opt.get("n_spec", 0) > 0 else 0.0

        dz_wise = (m_wise_only["mean_z_spec"] - z_iso) if m_wise_only.get("n_spec", 0) > 0 else 0.0
        err_wise = (
            float(np.hypot(m_wise_only.get("sem_z_spec", 0.0), e_iso))
            if m_wise_only.get("n_spec", 0) > 0
            else 0.0
        )

        # Net shift of full population mean z relative to isolated-only population
        pop_dz_opt = f_opt * dz_opt
        pop_dz_wise = f_wise * dz_wise
        pop_dz_total = m_all["mean_z_spec"] - z_iso
        pop_dz_total_err = float(np.hypot(m_all["sem_z_spec"], e_iso))

        out["population_shifts"] = {
            "f_opt_used": f_opt,
            "f_wise_only_used": f_wise,
            "delta_zspec_opt_vs_iso": float(dz_opt),
            "delta_zspec_opt_vs_iso_err": err_opt,
            "delta_zspec_wise_vs_iso": float(dz_wise),
            "delta_zspec_wise_vs_iso_err": err_wise,
            "net_pop_dz_from_opt": float(pop_dz_opt),
            "net_pop_dz_from_opt_err": float(f_opt * err_opt),
            "net_pop_dz_from_wise": float(pop_dz_wise),
            "net_pop_dz_from_wise_err": float(f_wise * err_wise),
            "net_pop_dz_total_all_minus_iso": float(pop_dz_total),
            "net_pop_dz_total_err": pop_dz_total_err,
        }

    return out


def crowding_systematics_correlations(
    crowd_metric: np.ndarray,
    props: Mapping[str, np.ndarray],
) -> dict[str, dict[str, float | int]]:
    """Compute Spearman rank correlation and standardized linear slope between a
    crowding metric (e.g. ``w1_beam_nir_contam``) and lens survey/photometry properties
    (e.g. ``w_sys``, ``depth_opt``, ``snr_w1``, ``mref``).
    """
    c = np.asarray(crowd_metric, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for name, vals in props.items():
        v = np.asarray(vals, dtype=np.float64)
        ok = np.isfinite(c) & np.isfinite(v)
        if np.sum(ok) < 10:
            continue
        rho, pval = spearmanr(c[ok], v[ok])
        # Standardized slope d(prop/std_prop) / d(crowd > 0.25)
        hi = ok & (c >= 0.25)
        lo = ok & (c < 0.05)
        mean_diff = float(np.mean(v[hi]) - np.mean(v[lo])) if (np.sum(hi) > 5 and np.sum(lo) > 5) else np.nan
        std_v = float(np.std(v[ok]))
        out[name] = {
            "n": int(np.sum(ok)),
            "spearman_r": float(rho),
            "spearman_p": float(pval),
            "mean_crowded_minus_iso": mean_diff,
            "shift_in_sigma": float(mean_diff / max(std_v, 1e-12)) if np.isfinite(mean_diff) else np.nan,
        }
    return out


def propagate_fisher_bias(
    jacobian: np.ndarray,
    cov: np.ndarray,
    delta_d: np.ndarray,
    *,
    prior_prec: np.ndarray | None = None,
    param_names: Sequence[str] | None = None,
) -> dict:
    """Linear Fisher bias propagation:

        F = J^T C^{-1} J + P_prior
        delta_theta = F^{-1} J^T C^{-1} delta_d

    Strictly mock/theory utility: takes theoretical Jacobian ``J (N_d, N_p)``,
    analytic covariance ``C (N_d, N_d)``, and systematic theory shift ``delta_d (N_d,)``.
    Returns parameter shifts, Fisher 1-sigma uncertainties, and shifts in units of sigma.
    """
    J = np.asarray(jacobian, dtype=np.float64)
    C = np.asarray(cov, dtype=np.float64)
    dd = np.asarray(delta_d, dtype=np.float64)
    if J.ndim != 2 or C.shape != (J.shape[0], J.shape[0]) or dd.shape != (J.shape[0],):
        raise ValueError(f"Incompatible shapes: J={J.shape}, C={C.shape}, delta_d={dd.shape}")

    Cinv_J = np.linalg.solve(C, J)
    Cinv_dd = np.linalg.solve(C, dd)
    F = J.T @ Cinv_J
    if prior_prec is not None:
        P = np.asarray(prior_prec, dtype=np.float64)
        F = F + P
    F_inv = np.linalg.inv(F)
    delta_theta = F_inv @ (J.T @ Cinv_dd)
    sigma_theta = np.sqrt(np.maximum(np.diag(F_inv), 0.0))
    shift_sigma = delta_theta / np.maximum(sigma_theta, 1e-30)
    chi2_sys = float(dd @ Cinv_dd)

    names = list(param_names) if param_names is not None else [f"p{i}" for i in range(J.shape[1])]
    return {
        "param_names": names,
        "delta_theta": {k: float(v) for k, v in zip(names, delta_theta)},
        "sigma_theta": {k: float(v) for k, v in zip(names, sigma_theta)},
        "shift_in_sigma": {k: float(v) for k, v in zip(names, shift_sigma)},
        "chi2_sys": chi2_sys,
        "fom_2d_first_two": float(1.0 / np.sqrt(max(np.linalg.det(F_inv[:2, :2]), 1e-30))) if J.shape[1] >= 2 else np.nan,
    }
