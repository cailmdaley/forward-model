"""Star-centred 2D and azimuthal-harmonic halo & optical ghost-ring diagnostics.

Measures tangential shear, galaxy number density, size, and photo-z profiles
around bright stars (and matched random points) decomposed into circular
(`m = 0`) and diffraction-spike (`m = 4`: `cos(4 phi)` along 0/90 vs 45 deg)
azimuthal harmonics with spatial jackknife uncertainties.

Strictly star-centred (no galaxy-galaxy auto-correlations).
Not differentiable (NumPy/SciPy cKDTree spatial stacker).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "BrightStarAzimuthalResult",
    "stack_bright_star_azimuthal",
]


@dataclass(frozen=True)
class BrightStarAzimuthalResult:
    """Azimuthal harmonic profiles and 2D tangent-plane stacks around bright stars."""

    r_mid_arcmin: np.ndarray
    c4_dens: np.ndarray
    sig_c4_dens: np.ndarray
    s4_dens: np.ndarray
    sig_s4_dens: np.ndarray
    c2_dens: np.ndarray
    sig_c2_dens: np.ndarray
    gt_m0: np.ndarray
    sig_gt_m0: np.ndarray
    gt_c4: np.ndarray
    sig_gt_c4: np.ndarray
    size_m0: np.ndarray | None
    sig_size_m0: np.ndarray | None
    size_c4: np.ndarray | None
    sig_size_c4: np.ndarray | None
    w_2d: np.ndarray
    gt_2d: np.ndarray
    size_2d: np.ndarray | None
    z_2d: np.ndarray | None
    rmax_arcmin: float


def stack_bright_star_azimuthal(
    star_ra: np.ndarray,
    star_dec: np.ndarray,
    gal_ra: np.ndarray,
    gal_dec: np.ndarray,
    gal_e1: np.ndarray,
    gal_e2: np.ndarray,
    gal_w: np.ndarray,
    *,
    gal_size: np.ndarray | None = None,
    gal_z: np.ndarray | None = None,
    rmax_arcmin: float = 12.0,
    n_rbins: int = 24,
    n_grid: int = 48,
    n_jk: int = 32,
    chunk_size: int = 4_000_000,
    workers: int = 1,
) -> BrightStarAzimuthalResult:
    """Stack galaxies in `(r, phi)` around bright stars to separate circular ghost rings
    (`m = 0`) from N-S/E-W diffraction-spike residuals (`cos(4 phi)` at 0/90 vs 45 deg).
    """
    s_ra = np.asarray(star_ra, dtype=np.float64)
    s_dec = np.asarray(star_dec, dtype=np.float64)
    g_ra = np.asarray(gal_ra, dtype=np.float64)
    g_dec = np.asarray(gal_dec, dtype=np.float64)
    g_e1 = np.asarray(gal_e1, dtype=np.float64)
    g_e2 = np.asarray(gal_e2, dtype=np.float64)
    g_w = np.asarray(gal_w, dtype=np.float64)

    ra_sr = np.deg2rad(s_ra)
    dec_sr = np.deg2rad(s_dec)
    s_xyz = np.column_stack([np.cos(dec_sr) * np.cos(ra_sr), np.cos(dec_sr) * np.sin(ra_sr), np.sin(dec_sr)])
    tree = cKDTree(s_xyz)
    d_max_chord = 2.0 * np.sin(0.5 * np.deg2rad(rmax_arcmin / 60.0))

    n_jk_eff = min(max(2, n_jk), len(s_ra))
    order_ra = np.argsort(s_ra)
    s_patch = np.empty(len(s_ra), dtype=np.int32)
    s_patch[order_ra] = (np.arange(len(s_ra)) * n_jk_eff) // len(s_ra)

    w_2d = np.zeros((n_grid, n_grid), dtype=np.float64)
    gt_2d = np.zeros((n_grid, n_grid), dtype=np.float64)
    sr_2d = np.zeros((n_grid, n_grid), dtype=np.float64) if gal_size is not None else None
    z_w_2d = np.zeros((n_grid, n_grid), dtype=np.float64) if gal_z is not None else None
    z_2d = np.zeros((n_grid, n_grid), dtype=np.float64) if gal_z is not None else None

    r_edges = np.linspace(0.0, rmax_arcmin, n_rbins + 1)
    jk_w = np.zeros((n_jk_eff, n_rbins), dtype=np.float64)
    jk_c4 = np.zeros((n_jk_eff, n_rbins), dtype=np.float64)
    jk_s4 = np.zeros((n_jk_eff, n_rbins), dtype=np.float64)
    jk_c2 = np.zeros((n_jk_eff, n_rbins), dtype=np.float64)
    jk_gt = np.zeros((n_jk_eff, n_rbins), dtype=np.float64)
    jk_gt_c4 = np.zeros((n_jk_eff, n_rbins), dtype=np.float64)
    jk_sr = np.zeros((n_jk_eff, n_rbins), dtype=np.float64) if gal_size is not None else None
    jk_sr_c4 = np.zeros((n_jk_eff, n_rbins), dtype=np.float64) if gal_size is not None else None

    for i0 in range(0, len(g_ra), chunk_size):
        i1 = min(i0 + chunk_size, len(g_ra))
        gra = np.deg2rad(g_ra[i0:i1])
        gdec = np.deg2rad(g_dec[i0:i1])
        g_xyz = np.column_stack([np.cos(gdec) * np.cos(gra), np.cos(gdec) * np.sin(gra), np.sin(gdec)])
        dists, j_star = tree.query(g_xyz, k=1, distance_upper_bound=d_max_chord, workers=workers)
        hit = np.isfinite(dists) & (j_star < len(s_ra))
        if not np.any(hit):
            continue
        hi = np.flatnonzero(hit)
        js = j_star[hi]
        g_idx = i0 + hi

        dra = (g_ra[g_idx] - s_ra[js] + 180.0) % 360.0 - 180.0
        dx = dra * np.cos(np.deg2rad(s_dec[js])) * 60.0
        dy = (g_dec[g_idx] - s_dec[js]) * 60.0
        r = np.hypot(dx, dy)
        in_r = r < rmax_arcmin
        if not np.any(in_r):
            continue
        dx, dy, r, js, g_idx = dx[in_r], dy[in_r], r[in_r], js[in_r], g_idx[in_r]

        phi = np.arctan2(dy, dx)
        c2 = np.cos(2.0 * phi)
        s2 = np.sin(2.0 * phi)
        c4 = np.cos(4.0 * phi)
        s4 = np.sin(4.0 * phi)

        w = g_w[g_idx]
        gt = -(g_e1[g_idx] * c2 + g_e2[g_idx] * s2)

        ix = np.floor((dx + rmax_arcmin) / (2.0 * rmax_arcmin) * n_grid).astype(np.int64)
        iy = np.floor((dy + rmax_arcmin) / (2.0 * rmax_arcmin) * n_grid).astype(np.int64)
        in_box = (ix >= 0) & (ix < n_grid) & (iy >= 0) & (iy < n_grid)
        if np.any(in_box):
            np.add.at(w_2d, (iy[in_box], ix[in_box]), w[in_box])
            np.add.at(gt_2d, (iy[in_box], ix[in_box]), w[in_box] * gt[in_box])
            if sr_2d is not None and gal_size is not None:
                np.add.at(sr_2d, (iy[in_box], ix[in_box]), w[in_box] * gal_size[g_idx[in_box]])
            if z_2d is not None and z_w_2d is not None and gal_z is not None:
                zv = gal_z[g_idx]
                okz = in_box & np.isfinite(zv)
                if np.any(okz):
                    np.add.at(z_w_2d, (iy[okz], ix[okz]), w[okz])
                    np.add.at(z_2d, (iy[okz], ix[okz]), w[okz] * zv[okz])

        ir = np.clip(np.floor(r / rmax_arcmin * n_rbins).astype(np.int64), 0, n_rbins - 1)
        ip = s_patch[js]
        np.add.at(jk_w, (ip, ir), w)
        np.add.at(jk_c4, (ip, ir), w * c4)
        np.add.at(jk_s4, (ip, ir), w * s4)
        np.add.at(jk_c2, (ip, ir), w * c2)
        np.add.at(jk_gt, (ip, ir), w * gt)
        np.add.at(jk_gt_c4, (ip, ir), w * gt * c4)
        if jk_sr is not None and jk_sr_c4 is not None and gal_size is not None:
            sv = gal_size[g_idx]
            np.add.at(jk_sr, (ip, ir), w * sv)
            np.add.at(jk_sr_c4, (ip, ir), w * sv * c4)

    def _jk_ratio(num: np.ndarray, den: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tot_n = num.sum(axis=0)
        tot_d = np.maximum(den.sum(axis=0), 1e-30)
        mean = tot_n / tot_d
        loo = (tot_n[None, :] - num) / np.maximum(tot_d[None, :] - den, 1e-30)
        se = np.sqrt((n_jk_eff - 1.0) / n_jk_eff * np.sum((loo - loo.mean(axis=0, keepdims=True)) ** 2, axis=0))
        return mean, se

    c4_dens, sig_c4_dens = _jk_ratio(2.0 * jk_c4, jk_w)
    s4_dens, sig_s4_dens = _jk_ratio(2.0 * jk_s4, jk_w)
    c2_dens, sig_c2_dens = _jk_ratio(2.0 * jk_c2, jk_w)
    gt_m0, sig_gt_m0 = _jk_ratio(jk_gt, jk_w)
    gt_c4, sig_gt_c4 = _jk_ratio(2.0 * jk_gt_c4, jk_w)

    size_m0, sig_size_m0 = _jk_ratio(jk_sr, jk_w) if jk_sr is not None else (None, None)
    size_c4, sig_size_c4 = _jk_ratio(2.0 * jk_sr_c4, jk_w) if jk_sr_c4 is not None else (None, None)

    return BrightStarAzimuthalResult(
        r_mid_arcmin=0.5 * (r_edges[:-1] + r_edges[1:]),
        c4_dens=c4_dens,
        sig_c4_dens=sig_c4_dens,
        s4_dens=s4_dens,
        sig_s4_dens=sig_s4_dens,
        c2_dens=c2_dens,
        sig_c2_dens=sig_c2_dens,
        gt_m0=gt_m0,
        sig_gt_m0=sig_gt_m0,
        gt_c4=gt_c4,
        sig_gt_c4=sig_gt_c4,
        size_m0=size_m0,
        sig_size_m0=sig_size_m0,
        size_c4=size_c4,
        sig_size_c4=sig_size_c4,
        w_2d=w_2d,
        gt_2d=gt_2d / np.maximum(w_2d, 1e-30),
        size_2d=sr_2d / np.maximum(w_2d, 1e-30) if sr_2d is not None else None,
        z_2d=z_2d / np.maximum(z_w_2d, 1e-30) if (z_2d is not None and z_w_2d is not None) else None,
        rmax_arcmin=rmax_arcmin,
    )
