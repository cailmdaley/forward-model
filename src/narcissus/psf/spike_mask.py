"""Bright-star diffraction-spike / optical ghost-ring mask blueprint and
collinear high-ellipticity linear-streak detector for `narcissus.psf`.

Designed for UNIONS / CFHT MegaCam 3x2pt lens & weak-lensing catalogue hygiene
(and drop-in adoption by `CosmoStat/sp_validation`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SpikeTier:
    """Magnitude-binned N-S and E-W diffraction-spike / bleed-trail cross-mask tier."""
    g_min: float
    g_max: float
    w_ns_arcmin: float
    l_ns_arcmin: float
    w_ew_arcmin: float
    l_ew_arcmin: float


@dataclass(frozen=True)
class GhostRingSpec:
    """Annular optical ghost-ring mask around bright stars."""
    g_max: float
    r_in_arcmin: float
    r_out_arcmin: float


@dataclass(frozen=True)
class MaskBlueprint:
    """Complete bright-star diffraction-spike and optical ghost-ring mask recipe."""
    name: str
    spikes: tuple[SpikeTier, ...]
    ghost_ring: GhostRingSpec | None = None


DEFAULT_UNIONS_SPIKE_BLUEPRINT = MaskBlueprint(
    name="unions_megacam_tier2_recommended",
    spikes=(
        SpikeTier(0.0, 7.0, w_ns_arcmin=0.70, l_ns_arcmin=11.0, w_ew_arcmin=0.50, l_ew_arcmin=7.5),
        SpikeTier(7.0, 8.5, w_ns_arcmin=0.50, l_ns_arcmin=8.0, w_ew_arcmin=0.38, l_ew_arcmin=5.5),
        SpikeTier(8.5, 10.0, w_ns_arcmin=0.35, l_ns_arcmin=4.5, w_ew_arcmin=0.28, l_ew_arcmin=3.2),
        SpikeTier(10.0, 11.0, w_ns_arcmin=0.22, l_ns_arcmin=2.2, w_ew_arcmin=0.18, l_ew_arcmin=1.8),
    ),
    ghost_ring=GhostRingSpec(g_max=8.0, r_in_arcmin=5.5, r_out_arcmin=7.5),
)


def flag_bright_star_spikes_and_ghosts(
    pts_ra_deg: np.ndarray,
    pts_dec_deg: np.ndarray,
    star_ra_deg: np.ndarray,
    star_dec_deg: np.ndarray,
    star_gmag: np.ndarray,
    blueprint: MaskBlueprint = DEFAULT_UNIONS_SPIKE_BLUEPRINT,
    k_nearest: int = 4,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Flag sky positions (galaxies or HEALPix pixel centers) falling inside
    magnitude-scaled N-S/E-W diffraction-spike crosses or optical ghost rings.

    Returns `(in_spike, in_ghost)` boolean arrays of shape `(len(pts_ra_deg),)`.
    """
    pts_ra = np.asarray(pts_ra_deg, dtype=np.float64)
    pts_dec = np.asarray(pts_dec_deg, dtype=np.float64)
    s_ra = np.asarray(star_ra_deg, dtype=np.float64)
    s_dec = np.asarray(star_dec_deg, dtype=np.float64)
    s_g = np.asarray(star_gmag, dtype=np.float64)

    n_pts = len(pts_ra)
    in_spike = np.zeros(n_pts, dtype=bool)
    in_ghost = np.zeros(n_pts, dtype=bool)
    if n_pts == 0 or len(s_ra) == 0 or (not blueprint.spikes and blueprint.ghost_ring is None):
        return in_spike, in_ghost

    g_lim = max(
        max((t.g_max for t in blueprint.spikes), default=-99.0),
        blueprint.ghost_ring.g_max if blueprint.ghost_ring is not None else -99.0,
    )
    rmax = max(
        max((max(t.l_ns_arcmin, t.l_ew_arcmin) for t in blueprint.spikes), default=0.0),
        blueprint.ghost_ring.r_out_arcmin if blueprint.ghost_ring is not None else 0.0,
    ) + 0.5

    ms = s_g < g_lim
    s_ra, s_dec, s_g = s_ra[ms], s_dec[ms], s_g[ms]
    if len(s_ra) == 0:
        return in_spike, in_ghost

    sr, sd = np.deg2rad(s_ra), np.deg2rad(s_dec)
    tree = cKDTree(np.column_stack([np.cos(sd) * np.cos(sr), np.cos(sd) * np.sin(sr), np.sin(sd)]))
    d_max = 2.0 * np.sin(0.5 * np.deg2rad(rmax / 60.0))

    pr, pd = np.deg2rad(pts_ra), np.deg2rad(pts_dec)
    p_xyz = np.column_stack([np.cos(pd) * np.cos(pr), np.cos(pd) * np.sin(pr), np.sin(pd)])
    k_nn = min(k_nearest, len(s_ra))
    dists, idxs = tree.query(p_xyz, k=k_nn, distance_upper_bound=d_max, workers=workers)
    if k_nn == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    for kk in range(k_nn):
        hit = np.isfinite(dists[:, kk]) & (idxs[:, kk] < len(s_ra))
        if not np.any(hit):
            continue
        hi = np.flatnonzero(hit)
        js = idxs[hi, kk]
        dra = (pts_ra[hi] - s_ra[js] + 180.0) % 360.0 - 180.0
        dx = dra * np.cos(np.deg2rad(s_dec[js])) * 60.0
        dy = (pts_dec[hi] - s_dec[js]) * 60.0
        adx, ady = np.abs(dx), np.abs(dy)
        rr = np.hypot(dx, dy)
        gg = s_g[js]

        for tier in blueprint.spikes:
            mg = (gg >= tier.g_min) & (gg < tier.g_max)
            if np.any(mg):
                hit_sp = mg & (
                    ((adx < tier.w_ns_arcmin) & (ady < tier.l_ns_arcmin))
                    | ((ady < tier.w_ew_arcmin) & (adx < tier.l_ew_arcmin))
                )
                if np.any(hit_sp):
                    in_spike[hi[hit_sp]] = True

        if blueprint.ghost_ring is not None:
            gh = blueprint.ghost_ring
            hit_gh = (gg < gh.g_max) & (rr >= gh.r_in_arcmin) & (rr <= gh.r_out_arcmin)
            if np.any(hit_gh):
                in_ghost[hi[hit_gh]] = True

    return in_spike, in_ghost


def detect_collinear_streaks(
    x_arcmin: np.ndarray,
    y_arcmin: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    min_n: int = 6,
    strip_w_arcmin: float = 0.15,
    min_len_arcmin: float = 1.0,
    min_cos2dpa: float = 0.90,
    min_density_per_arcmin: float = 1.5,
    max_perp_rms_arcsec: float = 4.8,
) -> list[dict[str, float | int]]:
    """Oriented Hough/Radon linear-streak detector for satellite trails, meteors,
    and unmasked bleed trails on local tangent-plane high-`|e|` objects."""
    x = np.asarray(x_arcmin, dtype=np.float64)
    y = np.asarray(y_arcmin, dtype=np.float64)
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    if len(x) < min_n:
        return []

    pa = 0.5 * np.arctan2(e2, e1) % np.pi
    c2_obj = np.cos(2.0 * pa)
    s2_obj = np.sin(2.0 * pa)

    alphas = np.deg2rad(np.arange(0, 180, 2, dtype=np.float64))
    cands: list[dict] = []

    for alpha in alphas:
        ca, sa = np.cos(alpha), np.sin(alpha)
        c2a, s2a = np.cos(2.0 * alpha), np.sin(2.0 * alpha)
        m_al = (c2_obj * c2a + s2_obj * s2a) >= min_cos2dpa
        if int(m_al.sum()) < min_n:
            continue
        xa, ya = x[m_al], y[m_al]
        p = -xa * sa + ya * ca
        s = xa * ca + ya * sa
        pmin = float(np.min(p))

        for shift in (0.0, 0.5 * strip_w_arcmin):
            bidx = np.floor((p - pmin + shift) / strip_w_arcmin).astype(np.int32)
            ub, cnts = np.unique(bidx, return_counts=True)
            for h in ub[cnts >= min_n]:
                mh = bidx == h
                sh, ph = s[mh], p[mh]
                length = float(np.max(sh) - np.min(sh))
                if length < min_len_arcmin:
                    continue
                n_h = int(mh.sum())
                if n_h / max(length, 0.5) < min_density_per_arcmin:
                    continue
                p_rms_arcsec = float(np.std(ph)) * 60.0
                if p_rms_arcsec > max_perp_rms_arcsec:
                    continue
                cands.append({
                    "n_obj": n_h,
                    "pa_deg": float(np.rad2deg(alpha)),
                    "length_arcmin": length,
                    "perp_rms_arcsec": p_rms_arcsec,
                    "x_mean": float(np.mean(xa[mh])),
                    "y_mean": float(np.mean(ya[mh])),
                    "_idx": set(np.flatnonzero(m_al)[mh].tolist()),
                })

    cands.sort(key=lambda d: (-d["n_obj"], d["perp_rms_arcsec"]))
    kept: list[dict[str, float | int]] = []
    used: set[int] = set()
    for cand in cands:
        objs = cand["_idx"]
        if len(objs & used) >= 0.5 * len(objs):
            continue
        used |= objs
        kept.append({k: v for k, v in cand.items() if k != "_idx"})
    return kept
